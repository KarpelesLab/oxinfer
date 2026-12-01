//! The threads of the cluster's short work: a connection served, an address probed, a reverse
//! link kept. A thread that ends its job takes the next one instead of ending, so that work
//! which comes back every few seconds (a probe of each address, the connection it arrives on at
//! the other member, a reverse link replaced) starts no thread once the first ones exist. As
//! many threads as jobs ever ran at once; of those left without work, [`KEEP`] stay.

use super::lock;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};

pub(super) type Job = Box<dyn FnOnce() + Send + 'static>;

/// The most threads kept waiting for work.
const KEEP: usize = 16;

#[derive(Default)]
struct Queue {
    jobs: VecDeque<Job>,
    /// Threads waiting for a job.
    idle: usize,
    stop: bool,
}

#[derive(Default)]
struct Shared {
    q: Mutex<Queue>,
    cv: Condvar,
    /// Threads started, and jobs run, since the start.
    threads: AtomicU64,
    jobs: AtomicU64,
}

#[derive(Clone, Default)]
pub(super) struct Pool(Arc<Shared>);

impl Pool {
    /// Runs `job` on a thread that waits for one, else on a new thread. False when it will not
    /// run (the pool is stopped, or no thread could be started).
    pub fn run(&self, job: Job) -> bool {
        let sh = &self.0;
        let mut q = lock(&sh.q);
        if q.stop {
            return false;
        }
        q.jobs.push_back(job);
        if q.idle >= q.jobs.len() {
            sh.cv.notify_one();
            return true;
        }
        let me = sh.clone();
        let spawned = std::thread::Builder::new()
            .name("oxinfer-cluster-work".into())
            .spawn(move || me.work());
        match spawned {
            Ok(_) => {
                sh.threads.fetch_add(1, Ordering::Relaxed);
                true
            }
            // (A thread that waits, or ends its job, takes it; with none there is nobody to.)
            Err(_) if q.idle > 0 || sh.threads.load(Ordering::Relaxed) > 0 => {
                sh.cv.notify_one();
                true
            }
            Err(_) => {
                q.jobs.pop_back();
                false
            }
        }
    }

    /// Ends the threads that wait for work; those at work end after their job.
    pub fn stop(&self) {
        let mut q = lock(&self.0.q);
        q.stop = true;
        q.jobs.clear();
        drop(q);
        self.0.cv.notify_all();
    }

    /// Threads started and jobs run since the start.
    pub fn counts(&self) -> (u64, u64) {
        (self.0.threads.load(Ordering::Relaxed), self.0.jobs.load(Ordering::Relaxed))
    }
}

impl Shared {
    fn work(&self) {
        loop {
            let job = {
                let mut q = lock(&self.q);
                loop {
                    if let Some(j) = q.jobs.pop_front() {
                        break j;
                    }
                    if q.stop || q.idle >= KEEP {
                        return;
                    }
                    q.idle += 1;
                    q = self.cv.wait(q).unwrap_or_else(|e| e.into_inner());
                    q.idle -= 1;
                }
            };
            job();
            self.jobs.fetch_add(1, Ordering::Relaxed);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::mpsc;

    /// Jobs that follow one another run on one thread; jobs at once on as many; a stopped pool
    /// takes none.
    #[test]
    fn threads_are_reused() {
        let pool = Pool::default();
        let (tx, rx) = mpsc::channel();
        let mut ids = Vec::new();
        for _ in 0..50 {
            let tx = tx.clone();
            assert!(pool.run(Box::new(move || tx.send(std::thread::current().id()).unwrap())));
            ids.push(rx.recv().unwrap());
            // (The thread is back to waiting before the next job is given.)
            while lock(&pool.0.q).idle == 0 {
                std::thread::yield_now();
            }
        }
        assert!(ids.iter().all(|i| *i == ids[0]), "{ids:?}");
        assert_eq!(pool.counts().0, 1);
        // Three jobs at once: three threads, the first among them.
        let (go, wait) = mpsc::channel::<()>();
        let wait = Arc::new(Mutex::new(wait));
        for _ in 0..3 {
            let (tx, wait) = (tx.clone(), wait.clone());
            pool.run(Box::new(move || {
                tx.send(std::thread::current().id()).unwrap();
                let _ = lock(&wait).recv();
            }));
        }
        let mut at_once: Vec<_> = (0..3).map(|_| rx.recv().unwrap()).collect();
        at_once.dedup();
        assert_eq!(at_once.len(), 3);
        assert_eq!(pool.counts().0, 3);
        drop(go);
        pool.stop();
        assert!(!pool.run(Box::new(|| {})));
    }
}
