//! HTTP and cluster read deadlines that allow a retry when no data has arrived.

use std::io::{self, Read};
use std::net::TcpStream;

/// At the TCP layer, so that a TLS reader can still return buffered plaintext immediately and
/// can wait again for the rest of a record.
pub(super) fn read(mut tcp: &TcpStream, buf: &mut [u8]) -> io::Result<usize> {
    if buf.is_empty() {
        return Ok(0);
    }
    receive(tcp, || tcp.read(buf))
}

/// Wait for a read or a peek. Winsock documents a connection as indeterminate after a blocking
/// receive times out (SO_RCVTIMEO). Let WSAPoll time out instead. These sockets have a single
/// reader, so a ready socket should have data, EOF or an error for the following receive. If a
/// receive itself still times out, fail the connection so no caller retries it.
#[cfg(windows)]
pub(super) fn receive(tcp: &TcpStream, recv: impl FnOnce() -> io::Result<usize>) -> io::Result<usize> {
    use std::os::windows::io::AsRawSocket;
    use windows_sys::Win32::Networking::WinSock::{POLLRDNORM, WSAGetLastError, WSAPOLLFD, WSAPoll};

    if let Some(timeout) = tcp.read_timeout()? {
        let mut fd = WSAPOLLFD {
            fd: tcp.as_raw_socket() as usize,
            events: POLLRDNORM,
            revents: 0,
        };
        let ms = timeout.as_millis().clamp(1, i32::MAX as u128) as i32;
        // SAFETY: one writable WSAPOLLFD, whose socket is borrowed for the whole call.
        let n = unsafe { WSAPoll(&mut fd, 1, ms) };
        if n < 0 {
            // SAFETY: the thread's last Winsock error, immediately after WSAPoll.
            return Err(io::Error::from_raw_os_error(unsafe { WSAGetLastError() }));
        }
        if n == 0 {
            return Err(io::ErrorKind::TimedOut.into());
        }
    }
    match recv() {
        Err(e) if e.kind() == io::ErrorKind::TimedOut => Err(io::Error::new(io::ErrorKind::ConnectionAborted, e)),
        r => r,
    }
}

#[cfg(not(windows))]
pub(super) fn receive(_tcp: &TcpStream, recv: impl FnOnce() -> io::Result<usize>) -> io::Result<usize> {
    recv()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{ErrorKind, Write};
    use std::net::TcpListener;
    use std::time::Duration;

    #[test]
    fn idle_checks_leave_the_next_bytes_for_the_reader() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let mut writer = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        let reader = listener.accept().unwrap().0;
        reader.set_read_timeout(Some(Duration::from_millis(10))).unwrap();
        let mut byte = [0];
        for _ in 0..3 {
            let mut entered = false;
            let e = receive(&reader, || {
                entered = true;
                reader.peek(&mut byte)
            })
            .unwrap_err();
            assert_eq!(entered, !cfg!(windows));
            assert!(matches!(e.kind(), ErrorKind::WouldBlock | ErrorKind::TimedOut));
            let e = read(&reader, &mut byte).unwrap_err();
            assert!(matches!(e.kind(), ErrorKind::WouldBlock | ErrorKind::TimedOut));
        }
        reader.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
        writer.write_all(b"ab").unwrap();
        #[cfg(windows)]
        assert_eq!(
            receive(&reader, || Err(ErrorKind::TimedOut.into())).unwrap_err().kind(),
            ErrorKind::ConnectionAborted
        );
        assert_eq!(receive(&reader, || reader.peek(&mut byte)).unwrap(), 1);
        assert_eq!(byte, *b"a");
        for c in b"ab" {
            assert_eq!(read(&reader, &mut byte).unwrap(), 1);
            assert_eq!(byte[0], *c);
        }
        drop(writer);
        assert_eq!(read(&reader, &mut byte).unwrap(), 0);
    }
}
