# Several machines

Machines running oxinfer can work together in three ways:

- **A cluster**: every machine runs the whole server, and is told once of one other member.
  From then on the members find one another, measure the links between them, list each
  other's models, send each request to the member that should run it, and split a model too
  large for any of them between two. No machine is in charge. This page's first part.
- **Static peers** (`--peer`): one server is the endpoint and forwards to the servers it was
  given, with their API key (plain HTTP on a local network, HTTPS beyond). What the cluster grew from.
- **A split model by hand** (`split=HOST:PORT` and `oxinfer split-worker`): one chat model's
  layers on two machines, over plain TCP with a shared key. Kept as it was; a cluster sets the
  same thing up by itself, over its own links.

What was measured on real machines was measured on two DGX Sparks (GB10, 121 GB unified
memory, CUDA 13, Ubuntu 24.04, aarch64) joined by their two 200 Gb/s ports with a direct cable
(`10.100.80.1` and `10.100.80.2` on the first port, `10.100.81.1` and `10.100.81.2` on the
second), and by Wi-Fi (`192.168.0.50` and `.51`). These measurements used only those two
machines. Clusters of three and more members ran only
in the tests, as servers of one process on loopback ports.

## A cluster

```sh
# on the first machine: a server that takes part, and its secret
oxinfer web --host 0.0.0.0 --cluster
oxinfer cluster secret                      # prints oxc1-…

# on every other machine: the address of any member, and that secret
OXINFER_CLUSTER_SECRET=oxc1-… oxinfer web --host 0.0.0.0 --join 192.168.0.50:8080
```

That is all: the membership is kept on disk, so later starts need neither `--cluster` nor
`--join` (`--no-cluster` to stay out). A server that is already running joins with
`oxinfer cluster join HOST:PORT` (the secret on standard input, in `--secret-file`, or in
`$OXINFER_CLUSTER_SECRET`) or from the web GUI's Cluster page; both need the server's management
API to be writable: an API key, or a request from the server's own machine, which needs none
(the command run there, the GUI opened at `http://localhost`: [Who may ask](#who-may-ask)).
`oxinfer cluster status` prints the
members, `oxinfer cluster leave` leaves, `oxinfer cluster forget ID` drops a member that is gone
for good. `serve` takes the same options as `web`. Every `oxinfer cluster` command ends with
status 1 when the server answers an error or does not answer, with the error on standard error.

**An HTTP address or a cluster port.** Given a member's HTTP address, the server asks it for its
cluster port (`GET /v1/cluster/hello`, plain HTTP, no key) and dials that. A port that takes
the connection and does not answer within 3 s is asked again for 12 s, and then the join (or
connect) is an error that says the server did not answer (too busy), not a cluster handshake
with the HTTP port, which failed as `the member has a different cluster secret` before. A
cluster port closes at once a connection that does not start with a TLS handshake, so that a
cluster port given in place of the HTTP address is told apart without waiting (an older
member's cluster port keeps such a connection for its 8 s handshake limit: given its cluster
port, the join dials it after about 11 s, the first 3 s and those 8). Checked by `the_cluster_port_of_an_address`
(the HTTP address gives the cluster port, the cluster port gives itself at once, a port that
takes connections and never answers is that error after both waits, with short waits).

**One more address.** A member that the others do not lead to (it is on another network, and
none of the addresses the members pass on reaches it) is given by hand to a server that is in
the cluster already: `oxinfer cluster connect HOST:PORT` (the member's HTTP address or its
cluster port), or "Connect to an address" on the GUI's Cluster page. No secret is typed: the
server dials the address with the secret it holds, which stays where it is (the request is
`POST /v1/cluster/connect` with `{"addr": "HOST:PORT"}`, under the same rules as `join`: the
server's operator, not a user key, not another member). The command prints who answered,
`connected to NAME (node 1a2b3c4d) at HOST:PORT`, or the error (nothing answers there, `the
member has a different cluster secret`, the address is this node's own), and an error changes
nothing. The member that answered is from then on known at that address, which is tried,
measured and told to the other members as any other, and written to the state file with the
member's other addresses once the member has answered a poll: after a restart it is tried
again like them (for two minutes when nobody answers there, as said
[below](#the-members-and-the-map)).

| option | key | |
|---|---|---|
| `--cluster`, `--no-cluster` | `cluster` | take part (open the cluster port), or not even when the state says so |
| `--join HOST:PORT` | `join` | a member's HTTP address or its cluster port |
| `--cluster-secret S` | `cluster_secret` | the secret to join with; `@FILE` reads a file; default `$OXINFER_CLUSTER_SECRET` |
| `--cluster-listen ADDR:PORT` | `cluster_listen` | where the cluster port listens |
| `--cluster-advertise HOST[:PORT]` | `cluster_advertise` | one more address the others can reach this member at (repeatable) |
| `--cluster-dir DIR` | `cluster_dir` | the state directory (default `~/.cache/oxinfer/cluster`) |
| `--cluster-migrate 0` | `cluster_migrate` | do not move a loaded model to a much faster member ([below](#a-request-that-waits-and-more-copies-of-a-busy-model)); on by default |

Each installation makes a secret of its own the first time it takes part. Joining replaces it
with the cluster's: a machine is in one cluster at a time, and whoever holds a cluster's secret
is a member of it. The state directory (private to the user: mode 0700, the file 0600) holds
the secret, this node's own key, the cluster port, and the members' addresses. One server per
state directory: a second server on the same machine needs its own `--cluster-dir`.

**One member per state directory.** Because later starts need no flag, any `oxinfer serve` or
`oxinfer web` started on a machine reads the state directory, and one started beside the
machine's member (a test of something else, on another port) would be a member too: the same
node a second time, at a second cluster port, writing the state file the first reads. So the
server that is the member holds a lock on `member.lock` of the directory for as long as it is:
an advisory lock of the operating system (`flock`; `LockFileEx` on Windows), which ends with
the process however that ends, so a file left behind keeps nobody out (it is never removed).
A server that finds the lock held asks again for 5 s (the server it replaces may be on its way
out: after an update the new one takes over, on Unix in the same process, whose lock ends with
the `exec`), and then:

- started with no cluster flag, a member only by the state, it **takes no part**: it serves by
  itself as a server without a cluster does, with a key and a secret of its own in memory,
  opens no cluster port, connects to nobody, and writes nothing to the directory (`state.json`,
  `speed.json`). It says so once:

  ```text
  [cluster: the cluster state directory /home/u/.cache/oxinfer/cluster is that of another oxinfer server running on this machine (it holds the lock on /home/u/.cache/oxinfer/cluster/member.lock): one directory is one member. A member of its own takes a state directory of its own: --cluster-dir DIR (with --cluster, or --join HOST:PORT and the cluster's secret). This server takes no part in that cluster and writes nothing to the directory; --no-cluster: without a look at it]
  ```

  `GET /v1/cluster` has the reason as `cluster.in_use` (`enabled` false), and `oxinfer cluster
  status` prints it. `oxinfer cluster enable`, `join` and `secret` (asked of that server; the
  GUI's Cluster page) are errors with the same text while the member runs, and make it the
  member, with the directory's key, once the member has ended;
- started with `--cluster` or `--join`, it **does not start**: the same text is the error. (A
  server that was asked to be a member and silently was not would be found out later; under a
  service manager the start is tried again.)

`--no-cluster` starts a server that does not look at the state directory at all (and does not
wait those 5 s); a second member on one machine, on purpose, is `--cluster-dir DIR` with
`--cluster` or `--join`.

A member from before there was a lock (oxinfer 0.0.39 and earlier) holds
none. So a server that got the lock still dials the cluster port of the state file on its own
machine, with the directory's key, before it binds it: what answers with that same key is the
member, running (asked again for 5 s, as it may be ending), and the server stays out (or does
not start) as above, having written nothing but the empty `member.lock`. Nothing listening
there costs nothing, and something else that listens there and says nothing 2 s. This finds a
member that listens on the same address as the new server, or on every address, or where the
new one listens on every address; the lock does not depend on addresses.

What neither sees: a state directory whose member is not running. A server started on it is
that member (that is what a restart is). So a directory left from an earlier membership still
brings the server that reads it into the cluster, as a node of its own, beside the machine's
member on another directory: the default directory is `cluster` beside the prompt cache, which
follows `$HOME`, `$OXINFER_CACHE` (its parent's `cluster`) and `$OXINFER_PROMPT_CACHE`, so a
start with another environment reads another directory. `oxinfer cluster leave` asked of such
a server, or removing the directory, ends that.

**The cluster port.** Members talk on a port of their own, not on the HTTP listener: by default
the HTTP listener's address with its port plus one (`8081` beside `8080`; the next free one when
that is taken; the same one again at the next start). The reasons: the HTTP listener speaks
HTTP, plain or under TLS with a certificate for browsers ([HTTPS](server.md#https)); the members' links are mutual TLS with
a private certificate authority, and carry long-lived streams (a split model's rows: megabytes
per token, latency that matters) beside requests. A separate port can also be firewalled on its
own. A server that takes no part opens nothing, reads no state and behaves as before. The
address given to `--join` may be either port: the HTTP listener answers `GET /v1/cluster/hello`
without a key with the cluster port's number and nothing else (what a port scan would find). An
HTTPS listener is not asked: give the cluster port then.

**When the port is taken.** The port in use is written to the state file (`port`), and the next
start takes it again. When it is in use at that moment (the server this one replaces has not
ended yet), the start waits for it, up to 5 s, before it does anything else; a port given with
`--cluster-listen` is waited for as long, and is then an error. Past the wait the server listens
on the next free port and says so once (unless what holds the port is the member of the state
directory itself: "One member per state directory" above):

```text
[WARNING: cluster: port 18501, the cluster port used before, is still taken after 5.0 s (Address already in use (os error 98)): listening on port 18502 instead, from now on; the members are told as this node connects to them]
```

That port is from then on the one in the state file: the start after it takes it, not the first
one, even when the first is free again. The other members are told by the member itself, which
is the only one that knows: [below](#a-member-that-comes-back-on-another-port).

### Security

Design, in the order the bytes are made:

1. **The secret** is 32 bytes from the operating system's generator, written `oxc1-` and 64
   hexadecimal digits. Only generated secrets are accepted, never a phrase someone chose.
2. **The certificate authority.** `seed = HKDF-SHA-256(salt = "oxinfer cluster v1", key = the
   secret, info = "ca ed25519 seed")` (RFC 5869), and the seed is an Ed25519 private key. Every
   holder of the secret derives the same CA key; nobody else can.
3. **A node's identity** is an Ed25519 key of its own, random, kept in the state directory. Its
   node id is the first 16 bytes of the SHA-256 of its public key. At start the node signs
   itself a certificate with the CA key: subject its node id, the fixed name
   `node.oxinfer-cluster`.
4. **Every connection** on the cluster port is TLS 1.3 (that version only) where both sides
   present their certificate and accept only one signed by the CA they derived: the CA is the
   only trust root. The node id is read from the verified certificate and must be the id of the
   key it certifies. TLS, X.509, HKDF and Ed25519 are `purecrypto`'s (the crate behind the
   server's HTTPS and the model downloads); nothing cryptographic was written for this.

So the secret is never sent, nor a hash of it: it is only ever the input of the key derivation,
on each machine. A test records a handshake and a megabyte of traffic between two members and
looks for the secret's bytes, its text, their SHA-256 and SHA-512, a double SHA-256, the CA
key's seed, and the application's plaintext: none is there.

What others can do:

- **Someone who listens** sees that two machines made a TLS 1.3 connection to a port, the
  name `node.oxinfer-cluster` in its first message (so: that it is an oxinfer cluster), and the
  sizes and timing of what follows. In TLS 1.3 the certificates travel encrypted, so not the
  node ids either. The session keys come from an ephemeral key exchange: recorded traffic stays
  unreadable to someone who learns the secret later.
- **Someone who connects without the secret** receives the member's certificate (its node id,
  its public key, the CA's signature) and is then refused, having no certificate of the CA to
  show: the connection closes before any request is read. What it received is of no use for
  finding the secret short of guessing 256 random bits. The log says `a connection from ADDR
  was refused: the node that connected has a different cluster secret`.
- **Someone who answers in a member's place** (a spoofed address, a machine in the middle)
  cannot show a certificate of the CA: the connecting member refuses before it sends its own
  certificate or anything else, and reports `the member has a different cluster secret`.
- **Replay**: each handshake has fresh randomness from both sides and fresh keys; there is no
  0-RTT data and no session resumption between members; every record is authenticated with
  its sequence number. A recorded connection cannot be played back to either side.
- **Denial of service** is not defended against beyond timeouts: anyone who reaches the port
  can make a member spend a handshake (8 s at most each).
- **A member is trusted entirely.** Whoever holds the secret can add nodes, send any `/v1`
  request without an API key, have a member load models, and read the conversations routed
  through it, and have a member load, unload or download a model
  ([The models of a cluster](#the-models-of-a-cluster)). It is also told the hashes of the
  cluster's [API keys](#api-keys-in-a-cluster) (SHA-256 of 256 random bits each: of no use for
  finding a key) and can add records to them, an admin key of its own making included. It is
  sent the cluster's [Hugging Face token](#the-hugging-face-token-in-a-cluster), when an admin
  set one, and can replace it. The management endpoints of the
  membership (`join`, `leave`, `secret`, …) are not served over cluster links, the GUI's
  management API neither.
- **The secret at rest** is in the state file, readable by the user the server runs as (and by
  root). **Shown or typed in the web GUI** it travels over the GUI's own connection: over plain
  HTTP from another machine, in the clear. The page says so; `oxinfer cluster secret` on the
  machine itself, a loopback or tunnelled GUI, or HTTPS avoid it. `--cluster-secret VALUE` is
  visible in the process list: prefer `@FILE` or the environment.
- **Not covered**: the clients' connections to the HTTP port (the API key, and that port's own
  TLS: [HTTPS](server.md#https)), `--peer` (the same port, as a client of it), and
  `split=HOST:PORT`, which stays plain TCP with a shared key.
- **The HTTP port's certificate** is another one, for browsers and API clients: each member has
  its own (self-signed, or a public authority's for its own address), never derived from the
  secret and never copied between members. A member tells the others its fingerprint over the
  link (`tls` in each member's entry of `GET /v1/cluster`), so a GUI or a script that reached one
  member can check the certificate of another against what the cluster says. Members do not use
  one another's HTTP port: `--join HOST:PORT` and `oxinfer cluster connect` ask it one thing in
  plain HTTP, `GET /v1/cluster/hello` (the cluster port; served to everyone), and the link they
  then open is authenticated by the secret, so a wrong answer leads to a handshake that fails.
  `http://` or `https://` in front of that address is accepted and dropped.

**Reverse links** change none of this. They are connections to the cluster port like the
others: the member that opens one is the TLS client, both sides show their certificate, and
the node id of each end is the one in the certificate the other verified. Being the one that
opened the connection gives no say over what it is used for: the member that holds it uses
it to reach the node of that certificate and nobody else, so a holder of the secret that
names another member in its hello receives nothing meant for that member (a test does this).
The two extra messages (`{"take":true}`, `{"ok":true}`) and the number in the poll's answer
carry nothing secret.

**Changing the secret.** There is no rotation in place: a new secret is a new cluster. One
member leaves (`oxinfer cluster leave`: it takes a fresh secret), and the others join it. A
machine that still has the old secret is then refused by all of them. Certificates do not
expire (the secret is what is trusted, and a member with a wrong clock must not lock itself
out), so a secret that leaked has to be replaced this way.

None of this was reviewed by anyone but its author.

### Temporary files between members

[Temporary files](files.md) can be used from any reachable member that
accepts the same credentials. The file ID identifies the member holding
the bytes. A gateway sends the request on the authenticated cluster link,
including a reverse link or a route via a member connected to both ends.
Signed URLs use the gateway's origin, so a client never has to connect
to a worker's advertised address. The storage member verifies the
signature or checks the authenticated owner. API keys stay on the gateway.

The gateway resolves file IDs before routing ordinary inference and
stores requested output references when it receives the result. Static
`--peer` servers can run that inference, but do not share a file namespace.
The file store is memory-only and disappears on restart.

We tested this with separate Linux and Mac servers where only Linux
could initiate a connection. Each served as the gateway in turn. We
reserved files via MCP, uploaded and downloaded through the other member,
and compared just over 3 MiB byte for byte. A panorama and radial depth
map stored on one member produced a GLB on the other. Deleting it through
the first member invalidated its signed URL on both. The three-member
test also covers two members that can only communicate through a third.

A video job stays on the worker that accepted it. If the requested video
model is unavailable locally, a cluster gateway can choose a member that
advertises it. Job IDs locate the worker for status, events, content and
owner-only controls. A signed export of a video, soundtrack or thumbnail
creates a separate temporary file on the gateway handling the content
request. Deleting that file leaves the original job alone.

### The members and the map

A member is known by its node id and reached at any of several addresses: those it lists
(every IPv4 address of its interfaces when the cluster port listens on all of them, on Linux;
the listen address otherwise; `--cluster-advertise`), and those the others saw it connect
from. Each member exchanges with each other member its own state and the list of members and
addresses it knows, every two seconds while something is in motion and every fifteen when
nothing is ([How often the members talk](#how-often-the-members-talk)): a node that joined
through one member learns of the others from it, and they of it.

An address a member was only seen to connect from is tried by the member that saw it, and is
told to nobody before a handshake to it completed: from then on that member passes it on with
the others, and the member it belongs to lists it itself once another member names it among
its addresses (with its cluster port). So a member behind a NAT is not given out at the NAT's
public address, where nothing answers without a port forward, and the other members do not
keep trying it; the member that saw it still does, which is how it finds the member
[undialable](#a-member-nobody-can-dial-reverse-links), and how a port forward added later is
found. A member that runs a release before this one passes on every address it knows, as
before, and what a member already holds stays in its list until it restarts.

Each address is tried, every 30 s (a failed one sooner at first), and what works is measured:

- the **round trip** of a small request over the link (the least of three);
- the **throughput** of a bounded burst through the encrypted link, at first contact and
  every 10 minutes: at most 32 MB or 0.3 s when the round trip is under 2 ms, 4 MB under
  20 ms, 512 KB under 100 ms, 128 KB beyond. A slow link (a VPN, a WAN) is never loaded with
  more. The address's rate is the best burst of the last hour. It is what one thread encrypts
  and the other end decrypts in that third of a second, not the wire's speed: two machines
  joined by a 200 Gb/s link were seen at 391 Mb/s
  ([what was found](#the-links-rate-and-a-splits-estimate));
- the **MTU**: the smaller of the two ends' interface MTUs (Linux; not a probed path MTU: a
  smaller MTU on the way is not seen);
- the **link speed**: the slower of the two ends' interface speeds, where the driver reports
  one (Linux; not for Wi-Fi or virtual interfaces).

An address costs its round trip plus the time a megabyte takes at the measured rate; the
working address that costs least carries the member's traffic (the others stay as fallbacks,
tried in order when it fails). Addresses that cannot work are normal (another network's
address, a container bridge's that every machine has) and are shown as unreachable.

A Mac that sleeps when idle stops answering and is shown down until it wakes: `oxinfer serve`
and `web` keep it awake while they run ([`--allow-sleep`](web.md) turns that off).

A member that stops answering is shown **down** and tried again; back, it is used again. A
member that restarts comes back by itself, as the same node, on the same cluster port (or on
another when that one is taken: below). A
member that **leaves** tells the others and is forgotten by them. A member that is down for
good stays listed until `oxinfer cluster forget ID` (or the GUI's Forget).

Two things are given up by themselves. A node that connected (it holds the secret) but was
never reached, none of whose addresses answers, and that has neither connected nor asked
anything for two minutes, is dropped: a process that was a member for a run (`split_chat
--cluster`, below), not a machine to keep trying. And an address
remembered from before the last start is dropped when nobody answers there for two minutes:
the member, if it is one still, knows this node's address and comes back by itself. The
address given to join at is tried for as long as it takes.

**A farewell is not passed round.** A member that leaves says so to each member it reaches,
and each of them remembers it for 90 s, so that another member's list does not bring it back.
They also tell the others (`left` of the gossip), for the members the one that left could not
reach. Until 0.0.28 a member that heard `left` from another dropped the member named when it
was not answering its polls, remembered that for 90 s more from then, and told it on in turn:
among three or more members a farewell went round for as long as the member it named was not
up everywhere, which is the state of a member that is coming back. A member that came back
within those 90 s (it left and joined again, or it was told to forget one cluster and join
the same) was dropped again by each member that heard the others, and joined the map again
at its next connection: `[cluster: member … left the map]` and `joined the map` by turns in
the log, and for a member reached over reverse links, which take several exchanges to set up,
possibly no link at all in between. Now a farewell is told on only by the members that got
it from the member itself, a member that hears it from another takes it without telling it
on or renewing one it holds, and a member that connects to this one is not dropped on
another's word (it has come back). Read from the code and from one log of a cluster of five
(two members left and joined the map six times in a few minutes); the test of it
(`a_farewell_is_not_passed_round`: a member that cannot be dialed leaves and joins again
three times beside three others, is up for all within 20 s each time and is not dropped
again) also passes without the change with the tests' short intervals, so it holds the
behaviour and does not show the fault.

**The state file.** Members that answered at least once are written to it, with their
addresses. At a start the members it holds are looked for at those addresses, and stay in the
file while they are: a server that ends before it met them again (a start that failed a moment
later, a second restart within seconds) still has them at its next start. Until 0.0.28 the file
was written without them the moment the server started, and held them again only once they had
answered: a start that ended in between left a member that knew nobody. A node that **joins**
writes the member that answered its join to the file at once, as one of before (before, it
was written once it answered a poll, at the next tick: a server stopped within that second
came back with the cluster's secret and no member to meet). Checked by `a_join_is_kept_at_once`
(the file names the member as soon as the join answers; stopped at once and started again on
that file, the node and the member see each other up). **A join to a member that is down**
(`--join` at start, which takes the secret whether the member answers or not) is kept too:
the address given is written to the file (`join`) at once and tried every 30 s (sooner at
first), across restarts, until a member answers there; then it is that member's address like
the others and leaves `join`. An HTTP address is asked for its cluster port at each try (while
the member was down nothing said it: before, such an address was dialed as if it were the
cluster port, and the join never completed even once the member was up). `oxinfer cluster
forget ADDR` stops it, and `leave` or another join drops it. Checked by
`a_join_to_a_member_that_is_down_is_kept` (a node started with a join to the HTTP address of a
member that is stopped has the address in its file at once; stopped and started again
without the join, it lists it under `seeds`; the member started again on that address, each
sees the other up, the address leaves `join` and the member is in `members`). A member of before the
last start that is still looked for is listed by `oxinfer cluster status` (`looking for member
ID of before the last start at ADDR`, `cluster.seeds[].id`), and `oxinfer cluster forget ID`
stops that.

#### A member that comes back on another port

A member whose cluster port was taken when it started listens on another
([The cluster port](#a-cluster)). Nobody else knows: the others hold its addresses with the old
port, where nothing of it answers, and show it down. So it is the member that finds them:

- it connects to the members of its state file, as at every start. A member it reaches learns
  the new port from that connection (the port is in its first message) and from the list of
  addresses the member sends with its polls, tries them, and uses the one that answers: the
  member is up again without anything being typed;
- because the others cannot come back by themselves this time, the member does not give up
  the addresses it remembers after two minutes: it keeps trying them (every 30 s) until each
  member of before has answered, across further restarts too (`moved` in the state file), or
  is forgotten by hand;
- a member that hears another say a new cluster port (in a connection it opens, or in its
  state) drops the addresses it held of it on the old port once they do not answer, and does
  not take them back from a member that has not heard yet. The log says `[cluster: member
  1a2b3c4d listens on port 18502 now, not 18501: its addresses on the old port are dropped]`.
  An address the member lists itself is kept whatever its port (`--cluster-advertise
  HOST:PORT`), and so is one on any other port (a port forward given by hand). The ports a
  member left are kept in memory only: a member that restarts takes such an address again from
  its own state file, and gives it up after two minutes as said above;
- at most 16 addresses are kept for a member. When they are all taken, an address that does
  not answer and that the member does not list makes room for one the member lists, was
  reached at or connected from, so where it is now is never left out for where it was.

What made a member unfindable for good until 0.0.28 was the state file above: a start that
took a new port, wrote it, and ended before it had met anyone (its HTTP port was still held by
the server it replaced, say, so the start failed after the cluster port was open) left a file
with the new port and no member. The start after it listened on a port nobody knew and looked
for nobody. On such a cluster, one address is enough to mend it: `oxinfer cluster connect
HOST:PORT` on any member, with the member's new cluster port (its `GET /v1/cluster/hello` says
it), or on the member itself with any other member's address. On that cluster of five, the
member was up for the others and its key was theirs within seconds of one `oxinfer cluster
connect` run on it.

**Beside members of 0.0.27 and 0.0.28.** Those cannot be changed from outside, so:

- a member of an older release whose port changed, and that still knows the others, is used
  again by an updated member as by an old one (at the address its connections come from, or
  over its reverse links); the updated member also drops its addresses on the old port;
- a member of an older release that came back knowing nobody stays unfound until it is
  updated or given an address by hand: the fault is in what it wrote to its own state file,
  and no other member knows where it listens. One `oxinfer cluster connect` mends it, on that
  member or on any other (on an updated member, from its own machine, without a key);
- a member of an older release still gives up the addresses it remembers after two minutes
  when its own port has changed: members that were away for longer are met when they connect
  to it, which they cannot do before they know its port;
- members of an older release still pass a farewell round among themselves. An updated member
  neither passes on what it only heard nor drops a member that connects to it, so it keeps
  its link; two or more older members can go on dropping the member among themselves;
- a member of 0.0.27 or earlier is listed without a name or a version while there is no link
  to it, as it sends nothing of itself with its polls;
- an older member keeps the addresses on a port another member left, and passes them on. An
  updated member does not take them back for as long as it runs; after a restart it does,
  from an older member that still lists them (they are then shown as unreachable, and tried).

Read from the code, except the first point, which is in the tests with members that behave
as 0.0.27 in what they send: no cluster of mixed releases was run.

### How often the members talk

A member polls each other member over a connection it keeps open to it (`POST
/v1/cluster/gossip`: the members and addresses it knows and its keys out, the other member's
state, members and keys back; and which write of the
[Hugging Face token](#the-hugging-face-token-in-a-cluster) each has). To a member that takes it, the poll also carries the asking
member's own state (`node`), so one exchange brings both sides up to date.

- **Every 2 s while something is in motion**, as before. For a member A and its polls of B,
  that is: A has a request (run here or sent on), a download, a load queued or under way, a
  model in use, a split set up (as its front or holding its last layers), or drains, updates
  or is about to (it stays so for 2 s after the last of it); B said the same of itself
  (`node.moving` in its state); a request A sent on to B is running; B stopped or started
  answering in the last 30 s; any member joined, left, stopped or started answering in the
  last 30 s (A then polls every member fast); or a client read A's view in the last 10 s (`GET
  /v1/cluster`, `/v1/cluster/models`, `/v1/cluster/downloads`: the GUI's pages, which read
  them every few seconds, and `oxinfer cluster status`), so what a GUI shows is as old as it
  was before. A client that starts reading has the members whose state is older than 2 s
  polled at once.
- **Otherwise twice the interval before, up to 15 s**: 4 s, 8 s, then the idle heartbeat.
- **A change is told at once.** A member whose own state changes in a way the others route on
  or show polls them right then (those that take it), which carries its new state: its first
  request begins, or its last one ended 2 s ago; a model is loaded, unloaded, queued, loading
  or failed; a download starts or ends; its cache changes; it starts or stops draining or
  waiting for its turn to update; it takes or lets go of a split's last layers. It looks when a
  request begins or ends and every second, and tells at most once per 300 ms. A key made or
  revoked, and a change of the membership, poll every member at once. What moves all the
  time (the tokens per second, a download's bytes, the requests of a busy model) is not told
  this way: while it moves the member is in motion and polled every 2 s.
- **Before a decision, the members are asked.** Where a request that names a model runs,
  whether a model is split, and where a load or a download by hand goes (`models/load`,
  `models/place`, `models/route`, `downloads`) are decided on states at most 3 s old: a member that answers
  and was last heard longer ago is polled first, all such members at once, and waited for at
  most 2 s (then the decision is made with what there is; a request sent to a member that died
  is passed on or fails as said under [Failures](#failures)). While requests come, the members
  are polled every 2 s anyway and nothing is asked; the first request after a quiet time costs
  one exchange with each member over the connections kept. An unload by hand asks every
  member, as before.
- **A member that does not answer** is polled every 2 s for 30 s, then at the doubling interval
  up to every 15 s. One that answered before is polled at once when it connects to this member
  after a silence (it is back), and when it parks its first reverse link.
- **An older member** (oxinfer 0.0.27 or earlier, whose state has no `node.push`) polls every
  member every 2 s and tells nothing by itself: it is polled every 2 s for good, and nothing is
  expected from it ([Versions and updates](#versions-and-updates)).
- **Threads.** Each member is polled by one thread, kept for as long as the member is known
  (it ends when the member leaves or is forgotten). The probes of the addresses, the
  connections served on the cluster port and the reverse links run on threads that take the
  next job when theirs ends: as many as ever ran at once, of which 16 at most stay without
  work. Before, each poll of each member, each probe and each connection started a thread.

`cluster.traffic` of `GET /v1/cluster` counts all this since the start, and
`cluster.members[].poll_ms` is the interval each member is polled at now.

Measured on two servers of one machine (x86-64 Linux, `oxinfer serve --cluster` on loopback
ports, one address each, no model, nobody reading their view; 60 s after 75 s of running; the
threads counted with `strace -f -e trace=clone,clone3`; the polls by `cluster.traffic` now,
and before by their interval, which the thread count agrees with), per server:

| | threads started in 60 s | polls of the other member in 60 s |
|---|---|---|
| before | 34 (by the code: one a poll, 2 probes, and the 2 connections the other server's probes arrive on) | 30 |
| now | 0 | 4 |

The two servers together exchanged 8 polls in the minute, against 60. One run of each. Not
measured: a cluster of more than two members, members with several addresses, real machines,
and the same while requests run (the interval is then the 2 s of before, on one thread a
member instead of one a poll).

### A member nobody can dial: reverse links

A member behind a NAT (or a firewall that only lets it connect out) reaches the others, and
none of its addresses answers from outside. It is used all the same, over connections it opens
itself. Nothing is configured for it.

- **How it is found.** Member B tries every address it knows of member A, as above. When all
  were tried and none works, B says so in its answer to each of A's polls (`"reverse": 4` in
  the answer to `POST /v1/cluster/gossip`: keep four links open to me; `0` otherwise). It is
  what B measured, not a guess from the look of an address.
- **What A does.** It opens that many connections to B's cluster port, authenticated like any
  other, with the hello kind `reverse`, and leaves them idle: parked. One that B takes is
  replaced at once; one that was not taken is replaced after 30 s and closed after 90 s. A
  connection that cannot be opened is tried again after a growing delay (2 s, up to 32 s). A
  opens no more of them once B says it reaches an address of A, or has not answered a poll for
  a minute.
- **What B does.** When it needs a link to A and no address of A works (its poll of A, a
  client's request sent on to A, whole or streamed, a question about a model's files, a
  throughput burst, the rows of a split model), it takes the newest parked link, never one
  older than 60 s, and writes `{"take":true}`. A answers `{"ok":true}`; without that answer
  within 3 s the link is dropped and the next one is tried, so no request is written to a
  link A has given up. From there the link is what it would be had B dialed A: B sends the
  usual hello (`http`, `bench`, `split`), and A serves it with the code that serves a
  connection it accepted. When every parked link was just used, B waits up to 2 s for the
  next. It keeps at most 8 of one member. Compared with dialing, a link taken this way costs
  one round trip more (the take) and no handshake.
- **Whose link it is.** A parked link is kept under the node id of the certificate that
  opened it, the one the TLS handshake verified; the hello's content is not looked at for
  that. For a link to A, B takes from A's links and no others.
- **In the map.** B measures the reverse path as it measures an address (the round trip of
  three pings, the burst, the interfaces' MTU and speed), over parked links. It is listed
  with A's links (`reverse: true`), it is the link in use while no address works, and its
  cost and round trip are what the resolver uses for A: A is given requests and halves of
  split models like any member. An address that starts working is preferred from then on,
  and the reverse links go, after a while (next point).
- **No opening and closing by turns.** B goes on asking for links for 5 minutes after an
  address of A answered again, and A keeps the links it was asked for until B has not asked
  for 60 s. Before, B stopped asking at the first probe that succeeded and A closed its links
  at once: a member whose port answered one probe in two said `cannot dial this node: keeping
  reverse links open to it` and `reaches this node at one of its addresses again: no more
  reverse links to it` by turns, every few seconds, for hours (seen on a cluster of three,
  between one member and one that had stopped answering requests). While both exist, an
  address that works carries the traffic and the links stay parked as its fallback.
  `reverse_links_do_not_flap`: a member's port open for 0.4 s and closed for 1.2 s, three
  times, with the tests' timing (the hold is 3 s there): it keeps its links at every look
  (one every 50 ms), a streamed answer in flight over them ends well, and the links go once
  the port stays open. Not checked with real probe intervals, nor on a real network.

A member that connects to this one while there is no link to it is shown **unreachable**,
with the reason, not down: its own connections show that it is alive. That is the state of a
member behind a NAT for the first seconds, and for good when it is too old to open reverse
links (below). Its memory and models are not in the totals, it gets no request, and it is not
dropped as a node that was never reached for as long as it keeps connecting. What it says of
itself in its polls of this member (its name, version, addresses and models: `node` of the
poll) is taken in and shown all the same; until 0.0.28 that was dropped while there was no
link, and such a member was listed without a name or a version. A member of 0.0.27 or earlier
sends nothing of itself with its polls, so it stays without them until it is reached.

When neither of two members can dial the other, they do not meet: one of them has to be
reachable from the other.

### `GET /v1/cluster`

The answer is this member's own state (`object: "cluster.node"`, what it tells the others
at each exchange) and, under `cluster`, its view of the whole. Fields not listed here are as
for static peers below. Members ignore fields they do not know.

| field | |
|---|---|
| `version` | the oxinfer version |
| `node` | `id`, `name` (the host name), `protocol`, `protocol_min`, `port` (the cluster port), `addrs`, `draining`, `push` (true: it tells the others of its changes and takes theirs), `moving` (something is in motion on it: [How often the members talk](#how-often-the-members-talk)), `seq` (its start and a count: which of its states this is), `upgrade` (`can`, `blocked`, `state`: `current`, `blocked`, `waiting`, `ready`, `draining`, `upgrading`, `no_release`; `newest`: the newest version a member runs, when newer than this one; `published`: the newer release this member's own check found; `reason`: `member` or `release`, which of the two it updates for; `note`) |
| `device` | `backend` (`cuda`, `metal`, `vulkan`, `cpu`: the active backend, else the one a load would pick), `name`, `unified` (the GPU shares the machine's memory), `vram_total` / `vram_free` (a discrete GPU's own memory), `cpu`, `cores` |
| `memory` | `total` and `available` (the machine's), `budget` (what loaded models may take), `models` (what they take), `free` (what a load can still take now), `tails` (the last layers held for other members' split models, from the moment their load begins), `held` (what it cannot unload now: models in use, a load under way, `tails`) and `limit` (the most its models may take with that: [Where a model goes](#where-a-model-goes)) |
| `work[]` | the requests other servers sent here: `origin` (the name the sender gave it), `stage`, `tokens`, `idle_ms` (since its last sign of progress): what the sender's watch reads ([A member that takes a request and produces nothing](#a-member-that-takes-a-request-and-produces-nothing)) |
| `models[]` | per listed model: `id`, `kind`, `loaded`, `requests`, `forwarded` (those of its requests other servers sent it, by the sending server's name for itself: each takes its own off the count), `parallel`, `memory`, `source`, `options`, `on_disk`, `size` (its files), `need` (the memory a load takes), `device`, `split` (`worker`, `worker_name`: the member that runs its last layers), `state` and `load` (where a load by hand stands, as `GET /api/web/models`), `audio_out`, `arch` (the checkpoint's `model_type`), `layer_work` (of a model whose layers do not each run once: [Where a model goes](#where-a-model-goes)) |
| `speed` | what the member measured of itself, null until it has: `cpu_gbps` (the rates of its CPU kernels per format, GB/s), `formats` (their names), `basis` ([Where a model goes](#where-a-model-goes)) |
| `links[]` | the link this member uses to each other member: `id`, `rtt_us`, `bytes_per_sec`, `reverse` |
| `load` | `requests` (running here), `forwarding` (sent on to another member), `tokens_per_sec` (generated here, over the last 10 s), `peak_tokens_per_sec` (the best such figure since the start), `tokens_total`, `models.ID.tokens_per_sec` / `.peak_tokens_per_sec`, `.session_tokens_per_sec`, `.session_samples` |
| `disk[]` | the models in the cache: `model` (the name that loads it), `bytes`, `name` (the folder), `kind`, `audio_out`, `arch`, `layer_work` (as in `models[]`) |
| `partial[]` | the cache folders that are not a model yet (an interrupted download): `name`, `bytes` |
| `cache` | `free`, `total`: the disk of the cache (null where the system does not say) |
| `downloads[]` | the downloads that run or ended in the last ten minutes, as `GET /api/web/downloads/{id}` without `files` and `path` |
| `tails[]` | last layers held for a front: `front`, `model`, `from`, `bytes`, `connections`, `loading` |
| `cluster.enabled`, `.listen`, `.id`, `.protocol`, `.dir`, `.in_use`, `.seeds[]` | this member's part; `in_use`: why it takes no part although its state directory names a cluster (another running server is that directory's member; null otherwise); `seeds`: addresses it was given whose member it has not met yet (`addr`, `ok`, `error`, and `id` for a member of the state file not met since the start) |
| `cluster.members[]` | this member first (`self`), then the others: `id`, `name`, `state` (`up`, `down`, `unreachable`: it connects to this member, which has no link to it; `draining`, `upgrading`, `incompatible`), `error`, `version`, `protocol`, `seen_secs` (since its state was last heard), `poll_ms` (the interval it is polled at now), `addrs`, `device`, `memory`, `load`, `upgrade`, `models[]` (loaded models with `requests`, `parallel`, `queued`, `vram` and `replica` for automatic copies), `tails[]`, `forwarded`, `inflight`, `suspect` (`why`, `secs_left`, `strikes` while requests avoid it for having made no progress; null otherwise), `reverse` (`parked`: the reverse links it keeps open to this member; `kept`: those this member keeps open to it; `asked`: it said it cannot dial this member), and `links[]` |
| `cluster.members[].links[]` | per address: `addr`, `ok`, `preferred`, `rtt_us`, `bytes_per_sec` (the best burst of the last hour), `bytes_per_sec_last`, `bursts` (how many that is the best of), `burst_secs` (how old the best one is), `mtu`, `link_mbps`, `iface` (this machine's interface), `cost_us`, `error` (why the last try failed), `ok_secs` (seconds since it last answered; null: not since this server started), `tried_secs` (since it was last tried), `fails` (tries that failed in a row); and, while the member keeps reverse links open to this one, one more with the same fields for that path: `reverse: true`, `addr: "reverse"`, `parked` |
| `cluster.traffic` | since the start: `polls` (of the other members and peers), `pushes` (those made at once to tell of a change here), `on_demand` (those made at once before a decision), `gossip_in` (the members' polls answered), `poll_threads` and `work_threads` (threads started for the polls, and for probes, connections and reverse links), `work_jobs` (what ran on the latter) |
| `cluster.totals` | `members` (`total`, `up`, `down`, `unreachable`, `draining`, `incompatible`), `memory` (`total`, `used`, `available`, `for_models`: the sum of the members' `memory.free`; `unified_members`, `discrete_gpu_members`), `vram` (`total`, `free`; null without discrete GPUs), `compute[]` (`backend`, `name`, `count`), `requests`, `tokens_per_sec`, `peak_tokens_per_sec`, `models[]` (`id`, `members`, `split`) |

The totals count the members that answer. `tokens_per_sec` counts tokens where they are
generated (a forwarded request's on the member that runs it, a split model's on its front).
`peak_tokens_per_sec` is the sum of each member's best rate seen so far: an observation, not a
capacity; nothing is benchmarked to fill it. On machines with unified memory `memory` is also
what their GPU uses; `vram` is only the discrete cards' own (`free` is null until every such
member's backend runs and reports it). `available` is the operating system's figure, and Linux
counts the pages of a mapped model as reclaimable: `for_models` is the one that knows what is
loaded.

Over cluster links only: `GET /v1/cluster/ping`, `POST /v1/cluster/gossip`, `/probe`, `/bye`,
and `POST /v1/cluster/node/load`, `/node/unload`, `/node/download`, `/node/download/cancel`.
For the operator (the management API's rules): `POST /v1/cluster/enable`, `/join` (`addr`,
`secret`), `/leave`, `/forget` (`id`), `/secret`, and the models' `POST
/v1/cluster/models/load`, `/models/unload`, `/models/place`, `/models/route`, `/v1/cluster/downloads`,
`/downloads/cancel`. For any client with the API key: `GET /v1/cluster/models`, `GET
/v1/cluster/downloads` ([The models of a cluster](#the-models-of-a-cluster)).

### Where a request runs

Any member can be asked. A request that names a model goes to the member that would **answer
it first**: for each member that lists the model, the time until the request ends there is
estimated from the placement's figures ([Where a model goes](#where-a-model-goes)):

- where the model is **loaded**: the requests ahead of it there, in whole rounds of as many as
  the model runs at once (`parallel`), each round the time of an answer (2,000 tokens) at the
  speed seen there for the model (else expected), then its own;
- where it would be **loaded**: the time until it can answer there (a download when the files
  are missing, the load, idle models to unload) and its answer at the speed expected there.

Those times are compared in steps of 25%. An idle GPU with the chat model already loaded
can take a new request immediately if its expected finish time is within 25% of the best
queued option, even across a rounding boundary. Within a step, the first choice is a member
with the model loaded and a free session, followed by one that would load it, then one where
the request would wait. A chat request goes to the member its **conversation** last ran on
while that member is healthy and has a session free, as with static peers below (the member the
client talks to also says when the conversation started, `X-Oxinfer-Conversation-Time`, so that
a member that takes it over writes the date of its first day in the prompt, as the first member
did: [sessions.md](sessions.md#the-default-system-prompt)). So a model
loaded on a slow member with a free session no longer takes a request that a much faster
member, busy for a moment, answers sooner; and a request that would wait behind others goes
to a member that loads the model only when that load is the sooner answer. (When the
placement has no figure for one of the members, or the model is split across two members
(the front has it, loaded or loading), nobody's time is used, and the order is the three
steps above, as before.)

The planner shares each peer's last announcement across requests. A new announcement
replaces it without changing any in-progress lookup. With two simulated GPU peers and
500 cached checkpoints advertised by each, planning a Glimmer Q8 request took 105 µs,
down from 808 µs when each lookup copied the announcements. With empty peer caches it
took 75 µs, down from 87 µs. These are medians of four runs of 200 plans on one
Threadripper 9970X core, excluding network and inference time. To repeat the benchmark,
run `cargo test --profile ci --all-features --lib glimmer_routing_bench -- --ignored --nocapture`.

Among the members of one step that the placement does not tell apart: one with the memory
free now, one with the files, the **newest oxinfer**, a **GPU** before a CPU, **fewer
requests** in flight, the **nearest** (by the link's round trip), then the member that was
asked. A member the model can never fit in (it exceeds its memory budget, or the member holds
memory it cannot unload now that leaves no room for it) is left out while another can take
it, and so is a member that is draining. A member that made no progress with a request
lately comes after every other, whatever it has loaded
([below](#a-member-that-takes-a-request-and-produces-nothing)). A model nobody lists
(`auto_models`: a repo id, a preset) goes by the same rules to a member that takes models on
request: this is how a model that is only in one member's cache is used from any member. A
chat model that fits no member whole goes to the member the placement makes the front of a
split (below). A model whose size no member knows (nobody has its files) is tried on the
member that was asked first, as before. A request another member forwarded runs on the member
it was sent to; only while it waits there for a session may it move on
([below](#a-request-that-waits-and-more-copies-of-a-busy-model)).

A model loaded on an older member is used before it is loaded afresh on a newer one (a load
costs seconds to minutes and the conversation caches are there); loaded on both, the newer one
is used. A loaded model is not moved by a request (only by the member that has it, when a much
faster member is free for it: [below](#a-request-that-waits-and-more-copies-of-a-busy-model)),
and a member where a load or a download of the model already runs is taken before any member
that would start one.

### Previewing a new request

Run `oxinfer cluster route MODEL` against the server that will receive the request.
Use the exact ID from `/v1/models`, including any quant suffix or local alias.
The first row is the predicted destination. Later rows are the fallbacks in order.
The command reads the current state without loading anything or reserving a session.

```sh
oxinfer cluster route AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF:Q8_0
oxinfer cluster route my-chat --server 127.0.0.1:8080 --json
```

The same preview is available to administrators through
`POST /v1/cluster/models/route` with `{"model":"my-chat"}` or the MCP tool
`oxinfer_model_route`. The response includes the model ID, `horizon_tokens` and
an ordered `candidates` array. Each row gives the member's `id`, `name`, `local`
flag, active and waiting `requests`, `parallel` limit, free sessions (`available`)
and `state` (`ready`, `queued`, `load` or `download`). Check `suspect`, `draining`
and `never` (over budget) for restrictions. An empty list means no reachable
server lists that ID. For models available only in a cache, use `cluster place`
to check possible placements.

`finish_seconds` includes an estimated wait or load and an answer of
`horizon_tokens` tokens. Its inputs include estimated `device`, `tokens_per_sec`
and the rate's `basis`. These fields can be null when the planner skips the
estimate, for example on a split. The first row can have a longer estimate
when an idle GPU can start immediately. For small models the planner treats
rates above 30 tokens/s as equally fast when choosing the nearest member.
The preview uses the uncapped rate to estimate elapsed time. A live route can change as
requests arrive or complete. Existing conversations, profiles, required
adapters and user keys with download restrictions can narrow the choices.

### A request that waits, and more copies of a busy model

**A request that waits moves.** A request that waits on a member for a session of its model
(stage `queued`: the model runs `parallel` requests at once and all are taken) is looked at
twice a second by that member, from its own queue: when another member has the model loaded
and would end it clearly sooner, it is sent there, as the request it was (its id, its cancel,
and the watch of the member it goes to, [below](#a-member-that-takes-a-request-and-produces-nothing)).
The member estimates when the request would start here (the answers that run have the
median length of this model's last answers here left, less what they already wrote, at
their own rate, and no less than the time they have gone without a sign of progress: an
answer that has said nothing for 5 s is not taken to end in the next 0.1 s, however fast the
model was seen to be, so that what waits behind a request that stopped leaves for a free copy
after seconds and not when the watch gives the request up; the requests that wait ahead of
it take the sessions in turn), and when it
would end on each member that has the model loaded (the requests there, in rounds of its
`parallel`, at the speed seen there for the model, plus 0.5 s to move it and 0.5 s more for
each step of distance: a link of 1 ms, 10 ms, 100 ms or beyond, reverse links being the far
ones). It moves when that is at least 25% sooner, and never when it would start here within
2 s. A request that has started (its session taken, anything of its answer sent) never moves.
The member the request waits on decides, the member that got it from its client or one it was
sent to: a request is sent on at most three times in all (`X-Oxinfer-Hops`, counted by each
member that sends it on: the first member sends it with 1; a member it arrives at with 3 keeps
it), over a cluster link only (not one forwarded by a static peer), and not a profile's
(`MODEL@PROFILE`, whose profile is on that member). Each move is to a member that ends it
clearly sooner, so it does not come back by itself; the count bounds it all the same. The
member that sent it on stays in the path: the answer passes through it, and a cancel there
reaches the member that runs it. An older member does not send on a request it was sent, and
ignores the count. That member's model need not have been listed anywhere else when the
request came: a copy loaded later (by hand, or as below) is found at the next look.

**More copies.** When every loaded copy is busy and chat requests keep waiting,
the member with the queue looks for another machine to load the model.

- After **2 seconds** it can start a copy on an idle GPU with the files already there.
  This early start requires room without evicting other models. It skips members with
  work in progress, reserved memory or too little reported free VRAM.
- After **20 seconds** it can also consider a download, a shared local path or freeing
  memory held by models unused for at least 10 minutes.

In either case the planner asks for a copy that can be ready within 5 minutes and run at
least a quarter as fast as the original. It compares the same hardware estimates on both
members, even if a speculative decoder made a previous answer unusually fast.
At most three members hold the model through automatic replication. One
member decides for a model: the one with the lowest node id among those that have it loaded
and requests of it waiting (`models[].queued` of their states); none decides while a member
loads the model, and the one that did waits 5 minutes before the next. The waiting requests
then move to the copy (above). The member that loaded a copy lists it under `copies` of its
state and unloads it once nobody used it for 10 minutes, while another member still has the
model. Each figure is in `REPLICAS` (`src/server/cluster/auto.rs`) and `OFFLOAD`
(`src/server/peer.rs`); none was measured: they are the order of a load and of an answer.

**A loaded model moves to a much faster member.** A chat model loaded on a member (not split,
not a copy another member asked for, not moved in the last 30 minutes) whose requests do not
wait there (one may run) goes to a member that runs it at least **twice as fast**, once such a
member is free for it: the one the placement ranks first ([below](#where-a-model-goes), the
estimates on both sides: what was seen of the model where it is loaded is not compared with a
guess elsewhere) among the members that run nothing, have the room without unloading a model
in use or used in the last 10 minutes, and would be ready within 5 minutes, **where the move
pays for its load**: the time it saves on the work expected of the model within the next 30
minutes (the tokens its requests produced on this member in the last 30 minutes, of the last
20 requests it keeps, and at least one answer of 2,000 tokens) is at least the time the load
takes there. That holds for 2 minutes without a break, with the same member, before anything is done. One member decides
for a model: the one with the lowest node id among those that have it loaded, while no member
loads it. The faster member is asked to load it; once it has, requests go there (the routing
above takes the member that ends them first, and requests that wait move to it), and the copy
on the slower member is unloaded as soon as no request of it runs or waits there: a request
that started there ends there. Not loaded there within 10 minutes, the model stays where it
was; loaded there, but the slower copy never free within 30 minutes more, both stay. A
member lists the models it is moving under `moving` of its state (`{ID: node id}`), and a
model moved to a member is not moved again from there for 30 minutes. Each figure is in
`MIGRATE` (`src/server/cluster/auto.rs`), and none is a measurement; what each is derived from:

| figure | value | from |
|---|---|---|
| `factor` | 2 | the error of the speed estimates. Against 23 GPU runs on four machines they are within 12%, against 19 CPU runs on two within 20% ([The estimates against runs](#the-estimates-against-runs)); a mixture of experts, a compute-bound model and the L40S were not run. With each side off by up to a third in opposite directions, an estimated ratio of (1 + 1/3) / (1 - 1/3) = 2 still means the member taken is not slower. Within the 20% seen, (1.2 / 0.8) = 1.5 would do; 2 keeps the third for what was not run |
| `payback` | 1 | the load against the speed-up. The copy where the model is serves until the other is loaded, so a move makes no request wait; it costs the other member the load (which also stands for the conversations' caches read again there). The time saved on the expected work must be at least that load's |
| `settle` | 2 min | a member free between two requests is not free: 2 minutes is an answer of 2,000 tokens at 17 tokens/s, and eight heartbeats of an idle cluster (15 s) |
| `cooldown` | 30 min | a move takes at most `max_ready_s` of a member's time: 30 minutes between two moves of a model keep loads to a sixth of the time for the slowest move taken, 3% for a load of a minute |
| `max_ready_s` | 5 min | as for another copy: a load, not a long download |
| `patience` | 10 min | twice `max_ready_s`: the load and the polls that tell of it |
| `unload_within` | 30 min | one `cooldown`: a model in use all that time where it was stays there too |

A model with waiting requests is not moved: another copy serves it sooner than a move does (it
needs no member to be idle, and leaves the copy that runs). With the payback, a model that is
already fast where it is moves only when it is used: at 100 tokens/s there and 250 on the other
member, an answer of 2,000 tokens saves 12 s, which does not pay a load of 60 s; 20,000 tokens
of use in the last half hour save 120 s, which does (`when_a_move_pays`). It is on by default;
`cluster_migrate=0` turns it off on a member (its models then stay; it may still receive
others' models). It is on because it only ever unloads a model once another member has it
loaded and nothing runs on it, it needs twice the speed by the placement's own estimates,
and it waits 2 minutes before a move and 30 minutes between two moves of a model, so that a figure that moves a
little does not move a model back and forth; what is not known is how close those estimates
are on real machines ([what to check](#what-to-check-on-real-machines)): a member whose
estimate is far above what it does takes models it then runs slower, which is what
`cluster_migrate=0` is for.

Checked by `offloading_a_waiting_request` (the decision: a request moves to a free copy when it
would wait 20 s here; stays when it starts within 2 s, when the copy is as busy, or ten times
slower; the third in a queue moves where the first would not; the nearer of two equal copies
is taken), `waiting_requests_go_to_a_new_copy` (two servers of one process: a member that runs
one request of a tiny model at a time, the first request held before its first token by the
tests' hook, two more waiting behind it; nothing moves while nobody else has the model; once
the other member loads a copy of two sessions, both waiting requests are answered there and
the first ends where it started; after short answers on the first member, a request that
waits there behind a held one stays there with a copy free elsewhere), and
`a_model_in_demand_gets_another_copy` (the other member, which lists nothing and takes models
on request, is made to load a copy while a request waits, the request is answered there, the
copy is listed under `copies`, and is unloaded once idle; the tests' fast timing: 1.5 s of
waiting, 3 s idle), `a_forwarded_request_moves_on` (three servers of one process: the first
lists nothing and sends what it is asked to the second, which runs one request of the model
at a time; a request it sent waits there behind one held by the tests' hook; once the third
loads a copy, the second sends the waiting request on to it, where it is answered, and the
held one ends on the second) and `a_loaded_model_moves_to_a_much_faster_member` (two servers
of one process, the second taken by the tests to run any model 10 times as fast as its
hardware says (`place::TEST_SPEEDS`): at 1.5 times nothing moves, nor at 10 times with
`cluster_migrate=0`; at 10 times the second loads the model while a request runs on the
first, the first keeps its copy until that request ends, then unloads it, the next request
asked of the first goes to the second, and nothing moves back; the tests' fast timing: 1.5 s
to settle). Across processes, by `tests/cluster_processes.rs`: separate `oxinfer serve`
processes of one machine on loopback ports, each with its own state directory, model cache and
secret, joined over HTTP and run with the tests' short intervals (`OXINFER_CLUSTER_FAST=1`,
under which a member measures nothing and takes the CPU rates a test wrote to its
`speed.json`): `a_loaded_model_moves_to_a_faster_process` (a member that has a tiny chat
model loaded, with rates of 0.1 GB/s, and one that lists nothing and takes models on request,
with 100 GB/s: the second loads the model, the first unloads its copy and says so in its log,
a request asked of the first is answered by the second, and nothing moves back).

`a_forwarded_request_moves_on_between_processes` uses three members. The first lists nothing
and sends 40 requests to the second, which runs one at a time. The test loads a copy on the
third only once all 40 have reached the second and at least ten are still queued there.
It checks that all 40 get replies and that the second member forwards some queued requests
to the third without the first sending any there directly. On four separate
machines: [On four machines of one LAN](#on-four-machines-of-one-lan) (a move from a Mac to
an RTX PRO 6000, and 35 of 40 waiting requests sent on from the Mac to a copy loaded on
another machine).

A copy that has answered nothing yet (just loaded, its first requests not started) takes
for itself, when it weighs sending a waiting request on, the speed the other copies were
seen at (their mean), as they are taken to run as here when they said nothing; 10 tokens/s
only when nobody has seen the model run. Before, it took 10 tokens/s against the others'
figures: across machines a copy of Qwen3.5-0.8B just loaded on an RTX 5080, which runs it at
about 370 tokens/s, sent 3 of the requests it had been sent back to the Mac they came from
(`it would start here in about 1100 s and end in 1200 s; there in 62 s`). Checked by
`a_fresh_copy_is_not_taken_for_slow` (`src/server/peer.rs`), and across machines by the same
run made again with the fix on the new copy's member: it sent 1 request back, on figures that
were right (`start here in about 26 s … there in 20 s`), where it had sent 3 on the guess.

### Where a model goes

One cost model decides every placement: which member a request has a model loaded on, where a
load by hand goes, where a download goes, and which two members split a model
(`src/server/cluster/place.rs`; every constant below is in its `POLICY`). Its estimates were
fitted on, and are checked against, runs on four machines
([The estimates against runs](#the-estimates-against-runs)): 23 GPU runs (an RTX 5080, an RTX
PRO 6000, a DGX Spark, an M3 Ultra; plain decoding and the default MTP draft) within 12% of
the estimates, 19 CPU runs (a DGX Spark's Grace CPU, a Threadripper) within 20%. Before that
fit, the same runs were 39% under to 15% over on the GPUs and 51% under to 33% over on the
CPUs; the rest of [what to check](#what-to-check-on-real-machines) was not.

For each placement that can be done (the whole model on one member, or split across a pair),
two figures are estimated, and the placements are ordered by one:

```text
cost = seconds until it can answer + work / speed
```

- **Seconds until it can answer**: the bytes to download at the member's download rate
  (below; members do not copy files to one another), the model's bytes read from disk at
  1.5 GB/s (a guess), the same for idle models that would be unloaded to make room, and 120 s
  when the memory it needs is held by models that are in use. Zero where it is loaded.

  **The download rate** of a member, bytes per second, is the first of:

  1. what it measured of its own downloads: the median of the rates of its last 5 downloads
     from the hub of 64 MiB or more, each `bytes fetched / seconds from its start to its last
     file whole` (a resumed part and a file already whole count nothing), kept in `speed.json`
     of its state directory and published as `speed.hub_bps` of its state;
  2. the median of what the other members measured (members of one cluster tend to share a
     network: a rate measured beside it is nearer than a guess);
  3. 20 MB/s: the median of what four machines of one LAN measured, one model each, with
     `oxinfer --model REPO` fetching anonymously (mizuki 102 MB/s, Qwen3-8B Q4_K_M, 5.03 GB in
     49 s; shiro 29 MB/s, Qwen3.5-9B, 19.3 GB in 658 s; the Mac Studio 14.8 MB/s, 29.3 GB of
     Qwen3.5 checkpoints in 1985 s; a DGX Spark on Wi-Fi 4.4 MB/s, 1.3 GB of Qwen3.5-4B in
     300 s). The figure was 50 MB/s, a guess: three of the four were slower.

  `ready = fetch bytes / download rate + bytes / 1.5 GB/s + ...`. Both the downloads of the
  web GUI and of the cluster (`POST /api/web/downloads`) and those of a load that fetches its
  model (a request for a repo id, a load by hand) are measured. 64 MiB: at 10 MB/s, 6.7 s of
  transfer against well under a second for the requests that start a fetch; five: one odd
  download does not move the median. Checked by `download_rates_measured_and_shared` (the
  order of the three, the median, the meter, the threshold); not checked on a running
  cluster.
- **Work**: 2,000 tokens for a request (an answer or two: a download only wins when the
  member that has the files is far slower), 50,000 for a load by hand and for what the model
  list shows (a session: the steady speed counts more).
- **Speed** depends on what kind of model it is:

  | class | which models | bound by | speed estimate |
  |---|---|---|---|
  | `llm` | chat and embedding models of 4 GB and more | memory bandwidth on a CPU or unified memory; the GPU's throughput when the weights fit it | `1 / (bytes per token / rate + layers x cost per layer)`, the formula of [`oxinfer --models`](cli.md) |
  | `compute` | image, video, speech, audio, depth and OCR models of 4 GB and more | compute | a GPU that holds the weights: 25x (CUDA), 12x (Metal), 2x (Vulkan) a reference CPU, counted as 15 tokens/s. Orders of magnitude, not measurements |
  | `small` | anything under 4 GB | latency | as its kind above, but nothing counts beyond 30 tokens/s: among members that fast, the member asked, else the nearest |

  The planner first uses the median decode rate of a **single reply** on that member
  (`load.models.ID.session_tokens_per_sec`). When the sample is empty, including on older
  members that report only aggregate peaks, it uses the member's measured CPU kernel
  rates or GPU bandwidth where available, then estimates from the hardware. A model in the catalog has its bytes per
  token and layers from there, in the format the release is stored in (FP8, MXFP8, NVFP4: its
  name does not say it; until December 24 such a release was taken for bf16 and its bytes per
  token guessed from its size); any other is taken to read 93% of its weights per token (for a
  mixture of experts the catalog knows, the share of its active parameters where the catalog
  has them, MiniMax-M2.7's 10 of 229B, else 10%). A catalog model that no member has the files
  of is taken to need the memory of its variant (`advisor::memory_of`) and to fetch its
  download, where the request gives no size: until then it was taken to need nothing, so it
  "fitted" members far too small for it. What a member already runs divides its speed
  (by one plus its requests). The cache (KV) a context takes is counted by neither the
  estimate nor a load's memory figure (a discrete GPU keeps 2 GB to spare for it); a sliding
  window or SSM layers therefore change nothing here.

  **The MTP draft.** Qwen3.5-4B and 9B decode with their own MTP layer by default
  (`qwen_mtp::BY_DEFAULT`, on every backend: the CLI and the server alike), which the estimate
  did not count: on the GPUs it was 18% to 39% under what those models did by default. It is now
  multiplied by the draft's gain where the model is one of those, in its own safetensors (bf16
  or quantized at load; a GGUF file is not counted, whether its conversion kept the layer not
  being known from its name), by where it decodes (`advisor::mtp_gain`):

  | where | gain | from (default over `--no-draft`, tokens per second) |
  |---|---|---|
  | CUDA, a discrete card | 1.23 | Qwen3.5-4B on the RTX 5080 106.7 / 88.4 = 1.21, on the RTX PRO 6000 164.6 / 141.9 = 1.16; Qwen3.5-9B on the RTX PRO 6000 111.8 / 83.4 = 1.34: their geometric mean |
  | CUDA, unified memory | 1.44 | Qwen3.5-9B on a DGX Spark 20.0 / 13.9 (its multi-token passes cost little more than one token's: `spec_cost`'s `CUDA_FAST`) |
  | Metal | 1.13 | the M3 Ultra: Qwen3.5-4B 86.2 / 78.4 = 1.10, 9B 53.0 / 45.2 = 1.17 |
  | the CPU | 1.3 | Qwen3.5-4B on the Threadripper 8.9 / 7.2 = 1.23, 9B on a DGX Spark's Grace 11.3 / 7.6 = 1.49: between the two |

  (The gain grows with the model: the draft costs a smaller share of a larger model's step.
  One figure per kind of device is what two models allow; each run is within 12% of its
  estimate on a GPU, 20% on a CPU, the draft counted.) A split decodes plainly: its halves are
  estimated without the draft.

  **The CPU estimates** are `1 / (bytes per token / (rate x fit) + layers x 0.15 ms)`, the
  rate being what the member's own kernels measured for the format (`calibrate`, below) and
  the fit 0.94 for bf16, 0.92 for q8, 0.8 for q4 and 0.86 for GGUF (`advisor::CPU_FIT`,
  `CPU_LAYER_MS`). They were 0.35 ms and 1.2, 1.1, 0.8, 0.78, fitted on one x86 machine; on
  a DGX Spark's Grace CPU and on that machine again (busy with other jobs then), a small and a
  large model of each format gave 0.09 to 0.2 ms a layer and fits of 0.78 to 0.97, and the
  earlier figures were 51% under to 33% over (Qwen3.5-0.8B q4 on the Spark, Qwen3.5-4B bf16
  on the Threadripper). The runs and both estimates are in
  [The estimates against runs](#the-estimates-against-runs).

  **A GPU** cannot be timed without loading a model: its rates are those measured on one
  reference device per backend (an RTX 5080 for CUDA, an M3 Ultra for Metal), **scaled by the
  device's memory bandwidth over the reference's** (decoding reads every weight once a token:
  it is bound by the memory). The bandwidth is what the member says (`device.bandwidth_gbps`
  of its state), else the maker's published figure for the device's name
  (`advisor::GPU_BANDWIDTH`: RTX PRO 6000 1792 GB/s, RTX 5090 1792, RTX 5080 960, L40S 864,
  DGX Spark's GB10 273, M3 Ultra 819, M4 Max 546, and the other current NVIDIA and Apple
  devices; the M5 Pro and Max figures are the M5's doubled and quadrupled, not checked). The
  basis then says `bandwidth` (`reference` on the reference device itself); a device the
  table does not name keeps the reference's rates (`estimated`), as before.

  **A bandwidth the member measured** comes first. Once, in the background (as its CPU rates),
  a member copies between two buffers of 256 MB on its GPU (CUDA: `cuMemcpyDtoD`; Metal: blit
  passes timed on the GPU, Vulkan unmeasured), 16 copies a round, the
  best of three rounds after one to warm up, each byte read and written once: a fraction of a
  second. A server starts its GPU with the first model it loads there, so this is done once
  that has happened (looked at every 2 s; it was every 30 s) and at a moment no request runs
  on the member. **A member that is never idle** (its requests overlap all the time) did not
  measure at all before: now, busy for 10 minutes without such a moment, it measures while
  its requests run, once a minute, and publishes the best figure from the fifth measurement
  on (5 minutes later), raised by the later ones; a request that runs during one is slowed for
  that fraction of a second. Such a figure is below the device's (the copies share its memory
  with the decoding; the best of five catches more of the moments between kernels and tokens
  than one), so the member keeps looking for an idle moment, whose figure replaces it; it is
  kept as measured busy (`"busy": true` in `speed.json`), published at the next start at once
  and looked at again the same way. Each figure is in `GPU_WATCH`
  (`src/server/cluster/place.rs`): the order of a decode's gaps and of a cluster's patience,
  not measured. Checked by `a_busy_member_publishes_its_gpu_bandwidth` (the watch on a clock
  of its own: measured at the first idle look once the GPU runs; busy all along, measured at
  10, 11, 12, 13 and 14 minutes, published at 14 with the best of the five, then raised; an
  idle moment's figure replaces it and ends the watch; a busy figure kept from before is only
  raised; ten failures end it) and `the_kept_gpu_figure`; on a busy RTX 5080 with the waits
  shortened (`OXINFER_CLUSTER_GPU_BUSY=AFTER[,EVERY]`, seconds, for such a run: 60 and 20
  there), the busy figure was the idle one ([below](#on-four-machines-of-one-lan)). It keeps
  the figure in `speed.json` of the state directory, for that device (its backend, name and
  memory), so that it is published from the next start on at once, and publishes it as
  `device.measured_gbps` (an older member does not; `device.bandwidth_gbps` stays the table's
  figure, which an older member reads as before). Seen on mizuki's `oxinfer serve` with a
  cluster state directory of its own: nothing until Qwen3-0.6B was loaded on its RTX 5080, then
  816 GB/s within 15 s in `GET /v1/cluster` and `speed.json`, and 816 at once after a restart
  with no model loaded. (A member that has started its GPU names its backend as it started,
  `cuda (sm_120)`: the placement took that for a machine without a GPU, and now reads the
  backend's first word.) A copy reaches less than the published
  figure, so a measured figure is brought to the published scale before it is compared with
  the reference's: divided by what the reference measures of its own (CUDA: the RTX 5080
  measured 818 GB/s of its 960, 0.852; Metal: 0.969, the M3 Ultra's 793.4 GB/s of its 819
  (the median of five runs): `advisor::GPU_MEASURED_SHARE`). The basis then says `measured`,
  the option's `why` ends with `bandwidth measured there: N GB/s`, and the line names it
  (`shiro (cuda, measured 1468 GB/s): est. …`); the reference device itself keeps its own
  rates (`reference`). Measured with `membench gpu-bandwidth` (the same function, five times):
  the RTX 5080 of mizuki 807 to 819 GB/s, shiro's RTX PRO 6000 1467 to 1470 GB/s (0.82 of its
  1792, beside the live server that used 10% of it), the Mac Studio's M3 Ultra 793 to 795
  GB/s, and again 792.7 to 794.4 (0.969 of its 819) when the factor was set from it, the DGX
  Spark's GB10 (`cuda (sm_121)`, unified memory) 226.1 to 226.9 GB/s, 0.18 s a run (0.830
  of its 273: the
  CUDA share puts it at 266 GB/s, 3% under its table's figure, within the placement's 10%, so
  the Spark keeps the CUDA share); no L40S. Checked by `a_measured_bandwidth` (advisor) and
  `a_measured_gpu_bandwidth` (the real cluster's states with those figures: shiro's and the
  Mac's estimates within 10% of their table's, a card measured far below its table estimated
  below it, a member that says nothing keeps `bandwidth`).

  **The reference rates** (`advisor::GPU_REFS`), fitted on the runs of
  [The estimates against runs](#the-estimates-against-runs), each brought to the reference
  device by the bandwidth its member measured: `1 / (bytes per token / (rate x scale) +
  layers x cost)`. CUDA (the RTX 5080): 0.04 ms a layer and 820 GB/s for bf16, from
  Qwen3.5-0.8B and 4B plain on the 5080, the RTX PRO 6000 and the DGX Spark (each pair of a
  small and a large model gives 0.038 to 0.041 ms and 743 to 836 GB/s); 850 GB/s for GGUF
  Q4_K, between Llama 3.2 1B Q4_K_M on the three (777 to 1008) and Qwen3-8B Q4_K_M on the
  5080 and the RTX PRO 6000 (762 and 811). They were 0.06 ms, 850 and 650: 34% and 35% under
  Llama on the two discrete cards, 15% to 17% under Qwen3.5-0.8B. Metal (now the M3 Ultra,
  which was run, in place of an M5 Max's figures from an earlier build, 400 GB/s for every
  format and 0.03 ms): 0.055 ms and 780 GB/s for bf16 from Qwen3.5-0.8B and 9B (4B checks
  it: 2% off), 590 for GGUF Q4_K from Llama (567) and Qwen3-8B (609); the old reference was
  25% to 39% under the M3 Ultra's Qwen3.5-4B and 9B. Brought to an M5 Max by the bandwidths
  (614 of 819 GB/s), the new figures are 22% and 25% under its 478 and 347 tokens/s of
  Llama 3.2 1B Q4_K_M and Q8_0 in [performance.md](performance.md#decoding-on-the-gpu), 3%
  over its 351 of Qwen3.5-0.8B q8 (an M5 Max was not run). Not measured again: q8 and q4 on
  CUDA (the first fit's 740 and 540 GB/s), any of them on Metal (they take bf16's figure), and
  GGUF types other than Q4_K (Q4_K's figure). The test that held Qwen3-8B `Q4_K_M` on the RTX
  PRO 6000 within a third of a run (169 tokens/s then, 220.8 now) holds it within 15%
  (`the_real_devices_by_bandwidth`: 227), and `the_estimates_against_runs` holds every GPU
  run within 12%.

  **Whether the model decodes on that GPU at all**: only where the backend has a decode plan
  for the model's family and reads its weights' format; elsewhere the GPU takes the prompt's
  matmuls and the tokens are decoded on the CPU, and the model is estimated at the CPU's
  speed (`advisor::family_decodes`, kept with the plan builders): CUDA and Metal decode Llama 3,
  Qwen3 / 3.5 / 3.6 / 3.8, Qwen4 and Qwen4-Exp, Gemma 3 / 4, Granite 4, Inkling-2 and
  Nemotron-H; Metal alone DeepSeek V4.1; neither GLM-5.3, Kimi, LongCat, MiniMax, Mistral Large 4,
  DeepSeek V4.0, ERNIE, Qwen2 / 2.5-VL, LFM3, Raon, Ripple (Ergo runs on the CPU alone);
  Vulkan has whole-token plans for supported dense Llama 3, Qwen3 / 3.5 and Gemma 3 / 4
  models. Placement still uses CPU rates for Vulkan until its speed model is calibrated.
  The family is the checkpoint's `model_type` when a member that has its
  files says it (`arch` of its listed models and of its cache's entries), else read from the
  model's name. For unknown families the table assumes device decoding on CUDA and Metal only.
  CUDA reads GGUF weights but the ternary types (Bonsai), no FP8 or NVFP4; it decodes mixtures
  of experts. A model larger than a discrete card's memory (or, on a DGX Spark, than half of
  it: the device keeps its own copy) and a model with `device=cpu` are estimated on the CPU.

  **A discrete GPU in use**: a member says the card's free memory (`device.vram_free`) and
  what each of its loaded models took there (`models[].vram`). A model that does not fit in
  the free memory and what its idle models took (with 2 GB to spare for its context) would be
  declined by the card: it is estimated on that member's CPU, and its row says `its GPU's
  memory is held by models in use`. Idle models there are unloaded for it, as before.
- **A split** runs at `1 / (share x time on the front + (1 - share) x time on the other +
  time on the link)`, where the link's time per token is its round trip plus what a token
  sends at its measured rate, **between those two members**: the row out (the hidden size, or
  GLM-5.3's hyper-connection copies of it) and the logits back, as `f32`, `(row + vocabulary)
  x 4` bytes from the model's configuration when the member that ranks has its files
  (`auto::split_token_bytes`), else a megabyte (Qwen3.5's 248,320 logits). Each half is
  estimated on the part of the model it holds (a GPU that takes its part decodes it there;
  it was half the model either way) and without the MTP draft. Its cost is multiplied by
  1.25, because a split model decodes plainly (no prompt cache, no draft). The
  same figure ranks it against one member that holds the model whole: a pair on a slow link
  loses to a slower member alone, and a member that holds the model whole is never half of a
  split.
- **A model whose layers do not each run once** (GLM-5.4: its 28 looped layers run twice, 106
  layer slots of 78 layers) is estimated by a token's work, not by the bytes held: a guessed
  bytes-per-token figure scales by the work over the bytes held, the layers' fixed cost is
  counted per slot, and a split's share is a share of that work at a cut outside the loop,
  each member holding the bytes of its side ([GLM-5.4](glm.md#glm-54)). The work per layer is
  read from the checkpoint's `config.json` and safetensors headers by a member that has its
  files (once per checkpoint, again when its `config.json` changes), and said to the others with
  the model's row: `layer_work` of `models[]` and of `disk[]` (`front` and `tail`: the
  embeddings' and the head's bytes; `held[]` and `work[]`: per layer, its bytes and what a
  token reads of them; `whole`: `[start, end)` of the layers a cut must not split, or null).
  Every placement uses it: a request's split and the members' order for a request (from the
  files when this member has them, else from the first member that says it), the models
  panel's placements, other copies and moves of a loaded model. It is said only of such a
  model: a member that does not know the field ignores it. A model no member says it of (all
  of them of an older release, or none with its files) is estimated from the catalog when it
  is one of its models: GLM-5.4's releases carry the checkpoint's `config.json`, from which the
  same per-layer bytes are computed (`advisor::layer_cuts`: each layer's parameters by the
  loader's tensor list, `glm5::weight_params`, times the release's download over its 754B
  parameters), so a model on no disk is cut and counted as its files would be
  (`place_tests` `a_catalog_loop_model_is_cut_as_its_files_are`: on a tiny GLM-5.4 the
  catalog's figures are the files' to the byte). Any other model no member says it of is
  estimated from its bytes held, as before. A `layer_work` whose lists differ in length, are empty or longer than 4096
  layers, or whose `whole` is out of them, is not read.

Costs within 10% of the best are equal (25% for a small model), so a figure that moves a
little between two polls does not move a model. Equals are told apart by: a member that has
the files; one that need unload nothing; the newest oxinfer (so that an older member is left
idle, and [updates](#versions-and-updates)); for a small model the member asked, then the
nearest; fewer requests; one member before a split; the node id. Except
for a small model, nothing in this depends on which member computes it: two members asked at
the same moment give the same answer from the same figures. (Each sees the others through its
own polls, up to two seconds old, so the figures can differ for that long.) A small model is
loaded by the member that was asked when it is fast enough: two members asked at once may
each load it.

**What a member measures of itself.** A member times its CPU kernels once: the rates at
which they stream weights of each format (bf16, q8, q4, GGUF Q8_0, Q4_K, Q4_0, Q2_K), in GB/s,
with the calibration of `oxinfer --models` (2 to 3 seconds, up to 0.9 GB of memory, on a
thread of its own five seconds after the cluster starts, never on a request's path). The
result is kept in `speed.json` of the state directory with the hardware it was measured on
(architecture, cores, CPU features, GB of memory, threads) and read from there at later
starts. It is `speed.cpu_gbps` of the member's state. Each member also tells the link it uses
to every other (`links[]`: `id`, `rtt_us`, `bytes_per_sec`, `reverse`), which is how a third
member knows the link between two. A member that says neither (oxinfer 0.0.27 and before) is
estimated from its cores, and the link between two such members from the asking member's own
links to each (both round trips, the slower rate); the protocol is unchanged.

**Memory.** A member's room is its `memory.free` less the loads that run there (their memory
is not in `free` before they end). A model larger than the room is still a place when idle
models can be unloaded for it (the cost of reading them back is added); larger than the
budget, never. An idle model used in the last 10 minutes (`models[].idle_secs` of the
member's state) is unloaded last (least recently used first, as the registry does), and
unloading it costs its reading back and 60 s more (its user waits for it: a weight, not a
measurement), in the memory and on a discrete card alike: a member where nothing someone
uses would go is taken before one where it would. On top of the weights nothing is counted for the context and the working
memory: the budget is the server's (`--memory-gb`), as before.

**What a member cannot unload counts, everywhere.** The models a request is using, a load
under way, and the last layers it holds for another member's split model (they are that
member's model: let go only 20 s after the front closed its last connection) are
`memory.held`. Idle models are unloaded for a load as before; but a model, or a split's last
layers, is **not loaded beside held memory beyond `memory.limit`**: the budget when
`--memory-gb` was given, else the machine's memory less its reserve (20% of it, at most 2 GB).
The load is refused with a 507 `insufficient_memory` that names what holds the memory. This
is one rule for a request that loads a model, a load by hand, a model listed on request
(refused before anything is fetched) and a split's last layers asked by a front; and what the
others route on: a member that would refuse is left out for a request while another member
can take it, is no place for the placement (`its memory is held by what it cannot unload
now`), and gets a split's half no larger than what it has left. A request that is refused so
by one member goes on to the next of its plan. (A model that is alone larger than the limit,
with nothing held, loads as before.)

Before, the last layers a member held were in its `memory.free` and in nothing else: its
own loads did not count them. A member of 121 GB that held 90 GB of them was sent a request
for a 55.6 GB model and loaded it beside them, 146 GB in all (why the request was sent there
was not looked into: its log does not say what the other members had free). Checked by `a_split_tail_counts_against_the_budget` (a member
that may hold 0.9 GB and holds a split's last layers refuses a model said to take 0.899 GB,
by request and by hand, with the reason, and keeps the layers; with a third member that
lists the model, the request is answered there; once the front unloads, the same load is
taken). Not checked on machines where the memory is real.

**`oxinfer cluster place MODEL`** prints the ranking a running server computes, for a model
of the cluster's list (by id or source) or any repo id or path; `--request` ranks for a
request instead of a load by hand, `--json` gives the figures. Run by hand between two
`oxinfer serve` processes of one machine (x86-64 Linux, 32 cores, an RTX 5080 of 16 GB; the
first with the machine's model cache, the second with an empty one and `--memory-gb 8`),
asked of the second:

```text
$ oxinfer cluster place Qwen/Qwen3.5-0.8B --server 127.0.0.1:18490
Qwen/Qwen3.5-0.8B: 1.8 GB in memory, 1.5 GB read per token (measured on this checkpoint); class small, bound by latency: the member that was asked, else the nearest that is fast enough
-> pc (cuda): est. 312 tok/s; alternative pc (cuda): est. 312 tok/s after a 1.8 GB download (about 36 s)
 1. pc: 312.0 tok/s on its GPU, cuda (reference); ready in 1 s; cost 1668 s
    the files are there and it fits (cuda); est. 312 tok/s on its GPU (cuda), ready in about 1 s
 2. pc: 312.0 tok/s on its GPU, cuda (reference); ready in 36 s; 1.8 GB to download; cost 1703 s
    it would be downloaded there first (cuda); est. 312 tok/s on its GPU (cuda), ready in about 36 s
$ oxinfer cluster place Qwen/Qwen3.5-9B --server 127.0.0.1:18490
Qwen/Qwen3.5-9B: 19.3 GB in memory, 15.9 GB read per token (measured on this checkpoint); class llm, bound by memory bandwidth on a CPU or unified memory, the GPU's throughput when the weights fit it
-> pc (cpu): est. 5.4 tok/s
 1. pc: 5.4 tok/s on its CPU (measured); ready in 13 s; cost 9251 s
    the files are there and it fits (cuda); est. 5.4 tok/s on its CPU, ready in about 13 s
```

(Both members are the one machine, hence the one name, written `pc` here: the first line of
each list is the member that has the files, the second the member asked, which would
download them. The 9B
checkpoint is larger than the card, so it is estimated on the CPU, and the member of 8 GB is
no place for it. A small model costs the same at any speed over 30 tokens/s.) Both members
had written their `speed.json` 14 s after their start, and showed it as `speed` in `GET
/v1/cluster` (bf16 76.2, q8 80.7, q4 86.7, GGUF Q8_0 79.2, Q4_K 86.5 GB/s; the two processes
timed themselves at the same moment) with their one link under `links` (8 us, 5.1 GB/s). On
this machine, which is the one the CPU estimate was fitted on, 5.4 tokens/s for Qwen3.5-9B
bf16, 57 for Llama-3.2-1B `Q4_K_M` and 15.2 for Gemma 4 26B-A4B 4-bit were printed, where
5.9, 60.7 and 15.9 were measured ([`oxinfer --models`](cli.md)'s table). Nothing was loaded
through these two servers, and no other machine was asked. (These are the estimates of the
first fit; the figures now are those of [The estimates against runs](#the-estimates-against-runs),
and this transcript was not made again.)

The same is `placement` of `GET /v1/cluster/models` (per model) and of `POST
/v1/cluster/models/place` and `/load`: `class`, `bound`, `line` (the placement and the next
other one, in one line), `compute`, `need`, `token_bytes`, `token_bytes_known`, and `options[]`, best
first, each with `members`, `how`, `split`, `share` (the front's), `tokens_per_sec` (or
`relative_speed` for a compute-bound model), `ready_secs`, `cost_secs`, `device`, `basis`
(`observed`, `measured`, `reference`, `bandwidth`, `estimated`), `fetch_bytes`, `evict_bytes`, `link`
(`rtt_us`, `bytes_per_sec`, `reverse`, `per_token_ms`, `measured`: by one of the two),
`by_hand` and `why`. `OXINFER_PEER_DEBUG=1` prints the line for each request that had a
choice (not run).

Not done, and not decided by this: members do not copy a model's files to one another, so a
member without the files always pays the hub's download; a pair one member of which lacks
the files is listed (`by_hand`) and never chosen; an idle model is unloaded for a load only
on the member the load goes to, by that member, as before (the placement counts what that
costs, and nothing more); a loaded model moves to a better member that frees up later only
when that member is twice as fast by these estimates (what the estimates' error allows), the
time saved on the expected use pays for the load, and the model is lightly used
([above](#a-request-that-waits-and-more-copies-of-a-busy-model)); more than two members never
share one model's layers.

**Reading the rates.** The current and peak throughput of a model include all its simultaneous
requests. The planner uses `session_tokens_per_sec` for the time one answer takes.
`session_samples` counts up to nine recent successful text replies generated on that member,
each measured from first to last token, including requests sent there by another member.
A reply counts once if it spans at least 16 tokens and 250 ms of decoding. This avoids
extrapolating from a short speculative burst. The server keeps the latest 128 qualifying
replies across models, for up to 30 minutes or until restart. With no samples, the rate
is null. A Glimmer Q8 server peaking at 150.7 tokens/s across several conversations can
therefore still advertise a per-reply rate of 47 tokens/s.

#### What to check on real machines

Everything here ran on one machine; the GPU estimates were since compared with runs on an RTX
5080, an RTX PRO 6000, a DGX Spark and an M3 Ultra, the CPU estimates with runs on a DGX
Spark's Grace and a Threadripper, and refitted
([The estimates against runs](#the-estimates-against-runs)); a split's share and link on one
machine ([below](#the-links-rate-and-a-splits-estimate)); the download rates of four machines
(above). Not the L40S, a split across machines through the cluster, nor the members' own
measured download rates on a running cluster. On the real cluster, with `oxinfer cluster place
MODEL` (and `--json`) on each member:

- `speed.cpu_gbps` in each member's `GET /v1/cluster` against what that member decodes: for
  a model loaded on its CPU, `tokens_per_sec` of its first option (basis `measured`) against
  `load.models.ID.session_tokens_per_sec` once it ran there (the option then says `observed`).
  The fit behind it ([`oxinfer --models`](cli.md)) was made on one x86 machine; a machine
  with unified memory may be far from it.
- The GPU estimates (basis `measured` or `bandwidth`: the reference's rates scaled by the
  device's bandwidth) against a run on each GPU: the RTX PRO 6000, the L40S, a DGX Spark, the M3
  Ultra. A 121 GB machine with a CUDA GPU in unified memory is taken to hold on its GPU only
  what fits twice in its memory, and to run at 273/960 of an RTX 5080 there.
- A split's `tokens_per_sec` and `link.per_token_ms` for GLM-5.3-Flash `Q4_K` on the two
  machines of the direct link, against the 7.1 tokens/s and 2.0-2.5 ms measured
  [there](#on-two-sparks), and that the pair named is the one on the direct link from every
  member, the one behind another network included.
- That `links[]` of each member's state names the address in use (the 200 Gb/s one), and
  that a member reached over reverse links shows `reverse: true` there.
- `speed.hub_bps` of each member once it has downloaded a model, against the download's own
  report; and the 1.5 GB/s of a load against a cold load on each member: they decide when a
  download to a faster member wins.
- The compute-bound classes (image, video, audio): the 25x / 12x / 2x were not measured at
  all.

#### The link's rate and a split's estimate

On two machines joined by a 200 Gb/s link, a split's log line said `181 GB over a 391 Mb/s
link (0.3 ms), est. 0.6 tok/s`, where about 6 tokens/s were measured. Read from the code (the
machines were not asked again):

- **The 391 Mb/s** is `bytes_per_sec` of the link in use: what the burst described under
  [The members and the map](#the-members-and-the-map) got through the encrypted link, at most
  32 MB in 0.3 s, by one thread on each side. The interface's own speed (`link_mbps`, 200000
  there) is only used for a link no burst measured. Each burst replaced the one before, so
  one made while both machines decoded on every core stood for ten minutes. Now the rate is
  the best burst of the last hour, and the view says how old it is (`burst_secs`) and what the
  last one got (`bytes_per_sec_last`). Whether 391 Mb/s was such a moment, or is what the
  link's encryption does on that CPU, is **not established**; if the latter, it is also what
  a split's rows get, which cross the same link.
- **The 0.6 tokens/s is not the link's doing.** At 391 Mb/s the megabyte a token is taken to
  send costs 21 ms, which alone would allow 46 tokens/s. The model was listed by the path of
  its GGUF file, and the catalog was only asked by repository id: not found there, the model
  was taken to read 93% of its 181 GB at each token, as a dense model does, where the catalog
  has 13.9 GB for GLM-5.3-Flash `Q4_K` (a mixture of experts). Now a path is looked up by its
  file's name (`GLM-5.3-Flash-Q4_K-00001-of-00002.gguf` is `ggml-org/GLM-5.3-Flash-GGUF:Q4_K`)
  or its folder's (`org--name`): the same estimate as for the repository id. A file renamed
  to something else is still taken as dense. What the line says now on those machines was not
  looked at.
- **The share and the link, checked across processes** (`a_split_costs_what_its_estimate_says`
  in `tests/cluster_processes.rs`): a tiny chat model said to take 1 GB, a member that gives it
  0.3 GB and one 0.9 GB, separate `oxinfer serve` processes on loopback. The placement gives
  the front a share of 0.3, and the cut made is that one (layer 1 of 4). A decoded token
  (over each of fifteen streamed answers from its second token to its last, the median) took
  0.165 to 0.186 ms with the model whole in one process, 0.223 to 0.233 ms split, in three
  runs: the link cost 0.037 to 0.066 ms a token. The estimate took a megabyte to cross the
  link with each token, 0.18 ms at the 6.3 GB/s the members measured between them on
  loopback (round trips of 9 to 96 us), since the tiny model's row and logits are 2 KB. Read
  from the model's configuration (above), it is 0.008 to 0.010 ms: the round trip, under the
  cost by 0.03 to 0.06 ms (what a hop costs beyond its bytes on loopback: the TLS records, the
  worker's thread waking; not added, being 30 to 60 us). The test uses one decode worker per
  process. It compares the greedy reply from the split with the whole model's reply and
  checks the reported estimate against the measured round trip plus the time for the model's
  row and logits at the measured bandwidth, allowing for rounding to the nearest microsecond.
  The test times both runs. Their wall-clock difference also includes host scheduling
  delays. To check the factor-of-three bound with a 50 µs margin on an idle host,
  run `tools/bench/with-lock.sh cargo test --profile ci --all-features --test cluster_processes -- --ignored --exact split_latency_on_an_idle_host --nocapture`.
  The halves were also estimated as half the model
  each whatever the share: a GPU that holds its 30% but not half the model was taken for the
  CPU; each half is now estimated on its own part. On the two Sparks the split by hand cost 2.0
  to 2.5 ms a token ([below](#the-link)) where this formula gives about 1.2 ms (1 MB of logits
  over a link that moves a megabyte in about a millisecond, and its round trip): that split
  decoded on the GPUs, whose transfers to and from the host are not counted, and the
  difference is 1% of its 100 ms a token. Through the cluster across machines: not checked.

### A model too large for one member

When a chat model's files are on the member that got the request, the model does not fit
that member's memory budget, and its architecture can be cut (the list under
[A split model](#a-split-model-by-hand-one-model-two-machines)), the placement
([Where a model goes](#where-a-model-goes)) ranks every way to run it: whole on a member that
can hold it, and split across each pair of members that have its files. When the best is a
split with the member that was asked in it, that member becomes the **front**: it loads the
first layers and asks the other member of the pair to run the last ones. That member loads
them inside its server, on request, over a cluster link: no `split-worker` to start, no key.
The rows cross the cluster's best address between the two, encrypted.

- **Which pair**: every pair of members of one oxinfer version that both have the files and
  that neither holds the model whole, each weighed by the speed expected of its two halves
  and by the link **between those two** (each member tells the others the links it measured;
  the member that computes this need not be one of the two). A pair on a slow link, a member
  behind another network say, is only taken when no other pair and no single member can run
  the model; a member that holds the model whole, even slowly, is compared with the pairs by
  the same figure and wins unless a pair is faster by more than a quarter.
- **Where it is cut**: where a worker would put it (by weight for GLM-5.3, else half the
  layers) when both members can hold their half and are about as fast; otherwise at the layer
  that gives each member no more than its memory budget holds and, within that, the front the
  share at which both halves take the same time (by the bytes of each layer's tensors for
  GLM-5.3, by the number of layers otherwise). The front says where in its hello (`from`).
- The files must be on both members: the same listed model (same id, same size on disk), or
  the same source found there (a repo in the cache, the same path).
- Both halves must compute the same: only members of the same oxinfer version are paired.
- The front is the member that was asked, when it is one of the best pair. A member that is
  not (it lacks the files, or two others make a better pair) forwards the request to the
  member of the pair with the lower node id, which becomes the front: a forwarded request, and
  a load another member or the operator asked of this member by name, take the best placement
  that has this member in front. A member's own view decides: two members whose figures
  differ for the two seconds between polls may choose differently, and the next point holds.
- A request for the model that reaches another member goes to the front: from the moment a
  member decides to be the front it says so, and the others leave the model to it. Two members
  that decide at the same moment: the one with the lower node id stays the front and refuses
  to be the other's worker, whose load fails; its next request goes to the front.
- The model is shown once in the totals, with both members. The member that runs the last
  layers counts their memory (`memory.tails`) and unloads idle models to make room for them.
- When the front unloads the model (idle, or by hand), the other member lets go of the last
  layers 20 s after the last connection closes.
- What a split model does not do is as below (plain decoding, no prompt cache, no drafts…):
  the front turns those off.
- Only two members: a chain across three or more is not built.
- When no pair can run it (the other member is gone, and nobody else has the files), the
  request goes on as on a server without a cluster. A model the member **lists** is then
  loaded there whole, though it is larger than the member's budget: `--memory-gb` says what is
  unloaded to make room, not whether a listed model is tried, and with nothing else held that
  load is the operator's to judge, as on a single server (a model that reads its weights from
  the disk at each pass runs so; one that does not ends as it would there). A model a request
  only names (`auto_models`) is refused with 507 `insufficient_memory`. So the request that
  follows the death of a split's other half is answered by the front alone when the front
  lists the model, slowly or not at all on real sizes: the split comes back with the first
  request after the other member does, once the front's own copy is unloaded.

An engine outside the server's model list can use the same thing from the library:
`Api::cluster_split(source, options, member)` sets up the link and returns the value for the
engine's `split` option. `examples/split_chat` does so with `--cluster HOST:PORT
--cluster-secret-file FILE [--cluster-member NAME]`: the process is a member of the cluster for
the run, and leaves it when it ends.

### The models of a cluster

For GGUF editions in one repository, each member advertises the bytes of the
selected weights, including their split parts. A shared n-gram table may count
toward several models. Use the folder size for total disk usage. A member with
only incomplete parts lists the folder as a partial download. A file listing
alone cannot establish integrity, so use `--verify` to check it against the hub.

Any member answers for the whole cluster, and a load, an unload or a download asked of one
member is done on the member it belongs on. What each member tells the others
([How often the members talk](#how-often-the-members-talk)) is all this is made from: nothing
more is asked of a member to show the list.

`GET /v1/cluster/models` (the API key, as for `/v1/models`) is every model the cluster has:
those a member lists, loaded or not, and those that are only in a member's cache.

For a picker, use `GET /v1/cluster/models?view=inventory`. It keeps the model IDs, kinds,
capabilities such as `world_mode` and `audio_out`, state, `listed`, `usable` and locations
(`loaded`, `loading`, `disk`, `split`). It skips placement, file sizes, options and per-member
model details. For a resource monitor use `?view=members` to skip models altogether.
Both return an empty `downloads` array. Read `GET /v1/cluster/downloads` for jobs.

The web GUI polls `?view=picker` for the management controls. With an admin key
this retains sources, load options, per-member progress, sizes and downloads.
It skips `place`, `placement` and `need` for each model. Opening the setup dialog
requests a fresh placement for that model via `POST /v1/cluster/models/place`.
With a user key the picker returns the same restricted result as `?view=inventory`.

The same permissions apply in all views. A user key sees only models it can use, member
names and IDs, the local flag and state. It gets no memory or disk figures.

```json
{
  "object": "cluster.models", "enabled": true, "self": "c1a3…",
  "members": [{"id": "c1a3…", "name": "pc", "self": true, "state": "up", "version": "0.0.26",
               "backend": "cuda", "device": "NVIDIA RTX PRO 6000", "budget": 216000000000,
               "free": 216000000000, "disk_free": 900000000000, "disk_total": 2000000000000,
               "auto_models": true}, …],
  "models": [{
    "id": "org/small", "kind": "chat", "source": "org/small", "options": [],
    "listed": false, "usable": true, "size": 3834152, "need": 3834152,
    "state": "disk",
    "loaded": [], "loading": [],
    "disk": [{"id": "57fb…", "name": "spark-1", "self": false}],
    "split": null,
    "members": [{"id": "57fb…", "name": "spark-1", "self": false, "listed": false,
                 "loaded": false, "state": "disk", "disk": 3834152}],
    "place": {"id": "57fb…", "name": "spark-1", "self": false, "how": "load",
              "why": "the files are there and it fits (cuda); est. …, ready in …", "files": 3834152,
              "need": 3834152, "fits": true, "room": true, "backend": "cuda",
              "free": 100133789696, "budget": 100597886976, "draining": false, "with": null, "est": {…}},
    "placement": {"class": "small", "line": "…", "options": [{…}]}
  }, …],
  "downloads": [{"id": "dl-1", "model": "org/other", "status": "downloading", "done": 1, "total": 2,
                 "member": {"id": "57fb…", "name": "spark-1", "self": false}, …}]
}
```

- `state`, seen from the member that answers: `loaded_here`, `loaded` (on another member),
  `split`, `loading`, `disk_here`, `disk` (in another member's cache, or listed there with its
  files), `listed` (its files are nowhere yet).
- `members[]`: per member that has anything of it, whether it lists it, its load state as
  `GET /api/web/models` gives it (`ready`, `busy`, `queued`, `waiting`, `downloading`,
  `loading`, `error`, `unloaded`; `disk` for a cache entry) with the last load's report
  (`load`), the memory it takes there, its device, the bytes of its files there (`disk`), and
  the member that holds its last layers (`split`).
- `usable`: a request that names it through this member runs. True for a listed model; for
  one that is only in a cache, when its name is a repo id (`org/name`, `org/name:QUANT`) and
  both this member and one that has it take models on request (`auto_models`, the command
  line's default, which needs a loopback listener or an API key). The request then goes to a
  member that has the files, by [the rules above](#where-a-request-runs), and that member
  lists and loads it: nobody lists it by hand. A cache entry that loads by a path (a GGUF file
  without a quantization in its name, a folder that is not `org--name`) is shown, and is
  loaded by hand.
- `place`: where a load by hand would go now (below), and `placement`: the whole ranking it
  is the first of, with the estimates ([Where a model goes](#where-a-model-goes)).
- `downloads[]`: the downloads of every member, the running ones and those that ended in the
  last ten minutes, as `GET /api/web/downloads/{id}` without the file list, with the member.

`/v1/models` shows the listed models and which members list each one.

#### Stable Diffusion adapters

Register each optional LoRA on the machine that holds the file using
`lora.ID=FILE` in its model options. For a shared alias, use the same ID
for the same adapter across machines. `GET /v1/models` and both full and
inventory views of `GET /v1/cluster/models` include the union of `lora_ids`
for each alias. A user key sees IDs from copies that are loaded or on
disk. The full administrator view also lists the IDs on each
`models[].members[]` entry.

Generate or edit with an ordered `loras` array. For example, if only one
worker has both `ink` and `lighting`, this request goes to that worker
even if a different machine already has the base model loaded.

```json
{"model":"paint","prompt":"A mountain village","loras":[{"id":"ink","scale":0.7},{"id":"lighting"}]}
```

Every candidate must advertise all selected IDs for the requested alias.
This also applies to static peers and fallback workers. Older workers
without a list can still serve requests that omit `loras`. If no eligible
machine offers the full selection, the server returns HTTP 400 with
`param` set to `loras`. The request carries only the IDs and scales.

#### Loading, unloading

`POST /v1/cluster/models/load` takes what `POST /api/web/models/load` takes (`model`, `id`,
`options`) and optionally `member` (a node id or its first characters, a host name, `self`).
Without `member` the model is loaded on the first member of the placement's order
([Where a model goes](#where-a-model-goes)), ranked for the work of a session:

1. a member where it is loaded already, then one where a load of it runs;
2. the members that can load it and are not draining, by cost: the time until it is ready
   there (the download, for a member without the files, at the rate assumed) plus the time
   50,000 tokens take at the speed expected there. A member that has the files (it lists the
   model with its files, or has them in its cache; this member also looks on its own disk)
   comes before one that would download them unless the other is so much faster that the
   download pays: the list says which, with both estimates;
3. a member that is draining;
4. the members the model can never fit in, or that lack a path's files.

A chat model that fits no member that has its files, and that two members of the same version
have, goes to one of those as the front of a split: the load sets the split up as a request
would ([A model too large for one member](#a-model-too-large-for-one-member)). The member
named with it (`with`) is the best of the pairs by what the members last said; the front
ranks them again itself when the load reaches it, and also finds members that have the files
under a path they do not list, so it may take another. A path that a member does not have is
not a place for it (`how: "missing"`): only repo ids are fetched. A member named with `member`
is asked whatever its place in the order.

```json
{"id": "big", "load": {"state": "queued"},
 "member": {"id": "57fb…", "name": "spark-1", "self": false},
 "chosen": false, "how": "load", "why": "the files are there and it fits (cuda); est. …, ready in …",
 "places": [{"id": "57fb…", "name": "spark-1", "self": false, "how": "load", "fits": true, …},
            {"id": "c1a3…", "name": "pc", "self": true, "how": "load", "fits": false,
             "why": "the files are there, but it takes more than its memory (cuda)", …}]}
```

`how` is `loaded`, `load`, `split`, `download` or `missing`; `why` says it in a few words,
with the speed and the time to be ready expected there (`the files are there and it fits
(cuda); est. 40 tok/s on its GPU (cuda), ready in about 13 s`); `est` has the same as numbers (an
entry of `placement.options`); `places` is every member that answers, in the order above, for
a GUI to offer the others, and `placement` the whole ranking, pairs included
([Where a model goes](#where-a-model-goes)).
`POST /v1/cluster/models/place` (same body, and `total`: the bytes of the download when the
caller knows them) answers `{"id", "model", "load": [places], "download": {"total", "have",
"places"}}` without doing anything. The load then runs on that member as one started from its
own GUI: its state is in `members[].state` and `.load` of the list, within two seconds (the
members are polled at once after the load is asked, and every 2 s while a client reads the
list).

`POST /v1/cluster/models/unload` (`id`, optionally `member` and `cancel`) unloads the model on
every member where it is loaded or being loaded, or on the member named: `{"id", "unloaded",
"cancelling", "members": [{"id", "name", "self", "unloaded", "cancelling", "error"}]}`. A split
model is unloaded on its front; the other member lets go of the last layers by itself. When
no member is named, the members are asked for their state first, so that a model a request
had loaded a moment ago is found.

#### Downloading

`POST /v1/cluster/downloads` (`model`, optionally `member` and `total`) starts the download on
a member and answers `{"member", "chosen", "why", "job", "have", "places"}`.

- When a member has the files already and no `member` is named: 409, code
  `already_in_cluster`, with the members that have them. They load there; nothing is fetched.
- Otherwise the first member of this order: not one that is draining; one whose memory
  budget the model fits (by `total`, when given); one with the room on its cache's disk for
  what is missing (`total`, less what an interrupted download left there, plus the margin the
  server keeps); then the placement's order ([Where a model goes](#where-a-model-goes)) of
  the members for this model, each taken to fetch what it lacks: the member where it would
  then run fastest, what an interrupted download left counted. Its `why` says the speed
  expected there. Without `total` the size is not known to the member that ranks (it does
  not ask the hub), and the order is as before: one where an interrupted download can go on,
  a GPU before the CPU, the memory free now, the newest oxinfer, the most memory free, the
  nearest, this member.
- The job runs on that member (`GET /v1/cluster/models`, `downloads[]`, shows it from every
  member); `POST /v1/cluster/downloads/cancel` (`member`, `id`) cancels it.

Free disk space is what the member's `statvfs` says (Linux, macOS); the static Linux binary
does not have it, and such a member is ranked without it. Copying a model's files from one
member to another is not done: a model on the Sparks is loaded on the Sparks, or downloaded
again to the member named. That is the obvious next step for a model whose best place is a
member that does not have it.

Deleting a model from a cache stays the business of that member's own GUI or API
(`POST /api/web/cache/delete`).

#### Who may ask

The operator is authorized on the member they talk to, exactly as for that member's own
management API: a loopback listener (with a loopback `Host`), or the API key (the member's
`--api-key`, or an admin key of the [cluster's keys](#api-keys-in-a-cluster); never a user
key, which is refused all of it), a JSON body, the page's own origin. A member that listens beyond its machine without an API key refuses all of
the `POST` endpoints above (403, `read_only`), for itself and for the other members alike, and
still shows the list. That is for the network: a request from the member's own machine (a
connection from a loopback address that no proxy passed on) is its operator's and needs no
key, for these endpoints and for `join`, `connect`, `leave`, `forget`, `enable` and `secret`
([From the machine itself](server.md#from-the-machine-itself)). So `oxinfer cluster ...` run
on a member manages that member, whatever address it listens on and whether or not it has
`--api-key` or stored keys. The exception is a member started with `--no-local-admin` (behind
a reverse proxy on its machine): the command then needs `--api-key KEY` there like anywhere
else, and the error it prints says so.

The member that was asked then asks the member that does the work, over a cluster link, on
endpoints that are served to members only: `POST /v1/cluster/node/load`, `/node/unload`,
`/node/download`, `/node/download/cancel` (403 for anything that does not come over a cluster
link). The link is mutual TLS between certificates that only holders of the secret can make
([Security](#security)): holding the secret is the authority between members, as it already
is for forwarded requests. The secret is not sent for this, nor anything derived from it. The
member that does the work does not look at its own management rules: a member without an API
key on a public address loads what another member's operator asks it to. Nothing here opens a
management endpoint to a client of the network.

### API keys in a cluster

The [API keys](server.md#api-keys) a member stores are the cluster's: a key made on one member
works on every member, and a key revoked on one is refused by all. The members tell one another
their records in the gossip they already exchange (over the cluster links, every 2 to 15 s),
and a member that makes or revokes a key polls the others at once instead of waiting for its
turn. What travels is each record as the store has it: the SHA-256 of the key, its name, role,
times of creation, last use and revocation. Never a key; a member cannot learn one from
another. Each side also sends a digest of its records, and leaves the records out once the
other side's digest says it has the same.

**No master, no clock.** The records are a set that only grows, and a record's revocation is
only ever set, never cleared: there is no operation that deletes a record or makes a revoked
key good again. Merging two copies is their union; a record that is revoked in either copy is
revoked in the result, with the earlier of the two times; the last use is the later of the
two. Because merging is the same whichever copy goes into which, and the same done twice, the
members agree whatever the order and the number of exchanges. So:

- two members that make keys at the same time both keep theirs, and each gets the other's
  (a key is its hash: two keys are never the same record);
- a revocation wins over any copy that does not have it, however old or new that copy is, and
  whatever the members' clocks say. A member that was down when a key was revoked comes back
  with a store that says the key is good; the first exchange with any member revokes it there,
  and nothing it sends can make the others take the key back;
- the times are only shown, never compared to decide anything.

This is why revoked records are kept for good: a record that was removed would come back, as
good, from a member that still had it. A timestamp or a version counter per record was the
other design considered; it needs either agreeing clocks or a counter that survives a member's
lost state, and buys the ability to un-revoke, which nothing here wants.

**Joining and leaving.**

- A member that joins a cluster takes the cluster's keys and keeps its own, which the cluster
  takes too: its operator made them on purpose. The consequence is that a key of one machine
  becomes a key of every member the moment the machine joins. Revoke the keys a machine
  should not bring before joining it.
- A member that leaves keeps its copy of every key it knew, the cluster's included: the
  cluster's keys go on working on it, and what the cluster does afterwards (a revocation, a new
  key) does not reach it. Revoke on that machine what it should no longer accept; it keeps the
  revocations it had heard of.
- Two names can be the same after a join (each member checks names against its own store
  only): `oxinfer keys revoke NAME` then answers that the name is not enough, and takes the id.
- From the first key a member hears of, it takes no request without a key on a non-loopback
  listener, as if the key had been made on it.

**Written to a member's store.** `oxinfer keys add` and `revoke` on a member's own machine may
write its store file directly ([API keys](server.md#api-keys): what the command does when no
server answers, or for a member started with `--no-local-admin`; any other member is asked
over HTTP from its machine, without a key, and makes the key itself). The member takes the change in
without a restart (five seconds at worst) and then polls the others, so it becomes the
cluster's like any other: a first key made this way on one member closes every member to
requests without a key.

**Until a member has heard.** A revocation holds on the member where it is made from that
moment, and on the others once they have exchanged gossip with a member that has it: on two
servers of one machine, 20 ms after the command returned (five rounds, each 20 to 22 ms). A
member that cannot be reached goes on accepting the key until it can, and a member that comes
back accepts it from its start until its first exchange.

**A user key's request sent to another member.** A member that takes a request with a user key
sends it only to a member that lists the model and has it loaded or on its disk (or, for a
model nobody lists, to one that has it in its cache and takes models on request). A member
that does not say whether a model's files are on its disk is used only while it has the model
loaded. The request is forwarded marked as a user key's (its name, the `X-Oxinfer-Forwarded`
header, ends in `/user`): the member that runs it gives it a user key's rights and holds its
loads to the cache whatever it arrived with, the link's authority included. So a request that
may not download on the member it was sent to may not download on the member that runs it.
The mark only ever narrows what a request may do.

**Older members.** A member of oxinfer 0.0.26 or earlier knows nothing of this. It ignores the
keys in the gossip (unknown fields are), so the cluster works as before, and it enforces none
of it: on a non-loopback address without `--api-key` it stays open to requests without a key,
with `--api-key` it accepts that key only (a stored key is refused there), and it treats a
forwarded user key's request as any forwarded request. The newer members still only send it
such a request for a model it has loaded or says is on its disk, so it is not asked to download
the model; a part that member lacks (a projector, a draft model) it would fetch. Update every member before
relying on user keys.

A `--peer` is given a key of the peer's (`key=KEY`): it must be an admin's there, since the
front reads the peer's `GET /v1/cluster`. A user key's request sent to a peer is marked in the
same way.

**Whichever member dials.** The keys ride in both halves of every exchange: a member's poll
carries its records (or their digest alone, once the other side said it has the same), and so
does the answer. Two members exchange them as long as one of the two reaches the other, in
whichever direction; a member whose own polls of another all fail still takes that member's
keys from the polls it receives, and gives its own in its answers. A member that was away
gets what it missed at its first exchange, and a member that joins later gets everything. So
a key that does not arrive means that no exchange happens at all: the two members do not
know of each other, or neither can open a connection to the other. On a cluster of five
members of 0.0.27, a key made on one member reached nobody while that member was down for
the others, on a cluster port they did not know: the picture of a member that came back
knowing no member ([above](#a-member-that-comes-back-on-another-port)), where no exchange
happens. That member's own log was not available to confirm it.

Checked, in `keys_travel_whichever_member_dials` (two servers of one process, twice): a member
whose cluster port takes no connection, once as a member of the protocol before reverse links
(the other member's polls of it fail from the first to the last, and it is shown unreachable
throughout) and once as a current one (reached over its reverse links); a key made on it works
on the other, a key made on the other works on it, each is revoked on the opposite side and
refused by both, and both stores hold both revocations. In `keys_reach_a_member_that_was_away`
(four servers of one process): a member stops; a key is made and the key it knows is revoked
on two other members; it starts again on its store, on another cluster port (its own is held
by something else), and takes the new key and the revocation, while the others go on refusing
the revoked key; a key made on it then works on the two others and is in their stores; a
fourth member joins through a member that made none of them and takes the two keys and the
revocation.

Checked, in `keys_written_to_a_members_store` (two servers of one process): a key written to
one member's store while it runs works on the other, which writes it; an admin key written to
the other's store works on the first; a revocation written to either store is refused by both
and written by both.

Checked, in `the_keys_of_a_cluster` (three servers of one process, tiny random checkpoints):
two members each make a key before they meet, and after one joins the other both keys work on
both, with their roles, and both stores hold both records and neither key; a user key made on
one member, sent to the other for a model only the first has, is answered (whole and
streamed), the model loaded on the first and not on the second; a model the first lists
without having its files is `model_not_available` on both, absent from the user key's
`/v1/models` and `/v1/cluster/models` on both, and not loaded; ten management endpoints refuse
the user key on both members and the admin key made on the other member is accepted; a third
member joins with a key of its own, and all three keys work on all three; a key is made on the
third with the second's admin key and reaches the others; the third stops with a store that
says a key is good, the key is revoked on the second, the first refuses it and writes the
revocation; the third starts again on its old store, and at every poll of the wait the first
and the second still refuse the key, until the third does too and has written the revocation;
the other keys are unchanged, the lists agree, a key's last use reaches every member; the third
leaves, a key is revoked in the cluster, and the third still accepts it. That a member which
runs a forwarded user key's request reaches no hub is checked in `a_user_key_downloads_nothing`
(a request carrying the mark and a link's or the server's own authority: `model_not_available`,
no connection to the test's hub; the same request without the mark does reach it), and that
the mark is put on what a user key's request forwards in
`a_user_keys_request_is_forwarded_as_such` (a stand-in peer that records the header). By hand:
two servers of one machine, one on a loopback and one on a non-loopback address, with
Qwen3.5-0.8B: the second refused requests without a key as soon as it had joined, a user key
made on the first listed and used the first's model through the second, and a revocation made
on the second was the first's. Not checked: a cluster of more than three members, two real
machines, a member of a released version (0.0.26) in the cluster (what is said of older
members above is read from the code: the field is new and unknown fields are ignored), a
partition that heals, thousands of keys (every record is sent whenever two members' digests
differ), and a member whose store file is lost (it would take the cluster's keys again at its
first exchange, revocations included).

### The Hugging Face token in a cluster

Each member downloads its models itself, so each needs the
[Hugging Face token](server.md#the-hugging-face-token) for a gated or private repository. An
admin sets it on any one member (the web GUI, or `PUT /v1/settings/hf-token`) and every member
has it; clearing it on any member clears it on all.

**What travels, and where.** The setting is one record: the token (or none, when it was
cleared), the time of the write in milliseconds, a random word of that write, and the account
the hub named. In the gossip the members already exchange, each says which write it has (the
time and the word: nothing of the token). A member that hears of an older write than its own
sends its record in its next word to that member, a poll or the answer to one. So the token
goes only to members, over the cluster's links (mutual TLS 1.3 under the cluster's
certificate authority, [Security](#security)), and only to a member that said it lacks it; a
member that makes a change polls the others at once. `/v1/cluster/gossip` is not served on the
HTTP port to anyone but a member's link, and nothing the HTTP port serves has the token:
`GET /v1/cluster`, the status and activity pages and `/v1/debug/threads` do not carry it. The
static peers of `--peer` (HTTP or HTTPS to a server's HTTP port, without the cluster) are told
nothing of it. This has nothing to do with the cluster secret, which is never sent.

**The newest write wins.** A member takes a record that is newer than its own (the later
time; at the same millisecond, the greater word) and ignores any other, so every member ends
with the same one whatever the order of the exchanges. A write is made at the writer's clock,
and never at less than one millisecond after the record it replaces: an admin's change always
replaces what that member knew, whatever the clocks. Two changes made on two members within
their clocks' difference, before either heard of the other, leave the one with the later
time; the other is lost, as when two admins save a setting at once.

**Clearing is a write.** It leaves a record without a token, with its own time. A member that
was down when the token was cleared starts with the token its store still has, uses it until
its first exchange with a member, then takes the cleared record: nothing it sends can make
the others take the token back, because its record is the older one. A member that joins
later is sent the current record by the first member it talks to, and a member that was away
when the token was set or replaced, likewise.

**A member's own environment goes first.** A member started with `HF_TOKEN` (or
`HUGGING_FACE_HUB_TOKEN`) in its environment downloads with that one. It still stores the
cluster's token and passes it on, and does not tell its own to anyone;
`GET /v1/settings/hf-token` on it says `"source": "env"`, and the GUI says so on that member's
page.

**Joining and leaving.** A member that joins with a record of its own (it was a server with a
token, or a member of another cluster) is treated as any member: the newer of its record and
the cluster's becomes everyone's. Clear the token on a machine before joining it if its token
is not to become the cluster's. A member that leaves keeps the record it had, token included,
and hears of no later change: clear it there, and replace the token on huggingface.co if that
machine should no longer be able to use it.

**Older members.** A member of a release without the setting (0.0.29 and earlier) says nothing
of which write it has, so it is sent no record: the token does not reach it, and its downloads
of gated repositories need `HF_TOKEN` in its environment as before. It ignores the field in
the gossip (unknown fields are), and does not pass the record on: a newer member gets it from
another newer member. This is read from the code and from the unit test of a member that says
nothing; no cluster with a released older member was run.

**A member is trusted entirely** ([Security](#security)): whoever holds the cluster secret can
run a member and is sent the token.

Tested with members of one process (`server::cluster::tests::hf_token`: set on one member and
taken by the other and by one that joins later through it, replaced, cleared on another
member than the one that set it, and a member stopped during the clearing that starts again
on its old store), and by hand on three servers of one machine
([The Hugging Face token](server.md#the-hugging-face-token)). Not checked: two real machines,
members whose clocks differ, a partition that heals.

The [CivitAI API key](server.md#the-civitai-api-key) (`/v1/settings/civitai-key`, for LoRA files
named `civitai:MODEL@VERSION`) goes round the cluster by the same exchange, as a record of its
own beside the token's (`civitai_key` next to `hf_token` in what the members tell one another):
the newest write of each is every member's, and clearing one leaves the other
(`the_civitai_key_of_a_cluster`, members of one process).

### Versions and updates

Every member says its oxinfer version and the range of cluster protocol versions it speaks
(now 1 to 2; oxinfer up to 0.0.26 speaks 1 only). Version 2 is version 1 with reverse links: a
member that speaks 1 only is not asked for any and opens none, and everything else between
the two is as before. Such a member behind a NAT stays `unreachable` for the newer ones.
Two members use the highest version both speak; when the ranges do not overlap
the connection is refused with a message that says which side to update, and the member is
shown as `incompatible`. Unknown fields are ignored, so a version can add fields without a new
protocol version.

The slower polls of an idle cluster and the changes told at once
([How often the members talk](#how-often-the-members-talk)) are such fields, not a protocol
version: `node` in a poll, `node.push`, `node.moving` and `node.seq` in a state. A member of
oxinfer 0.0.27 or earlier goes on polling every member every 2 s; a current member polls it
every 2 s too, for as long as its state does not say `node.push`, and never waits to be told
anything by it. So between the two everything is as old as it was before, and only current
members slow down with one another.

Among members the placement does not tell apart, work prefers the newest version, as above (a
member on which a model is expected to run faster by more than a tenth takes it whatever its
version). A member **updates itself once it has no work**
for either of two reasons: it sees a newer oxinfer in the cluster (`upgrade.reason: member`),
or its own release check found a newer published release (`upgrade.reason: release`,
`upgrade.published`). Every member makes that check by itself, at most once an hour (see
[Updates](web.md#updates)), so after a release the members update without one of them being
updated by hand first; once the first is back, the others see a newer member as well. It goes
through the same updater as the GUI's Update button and with its switches: not with
`--no-update-check`, not `--offline`, not in a build without the `update` feature, not when
the process cannot restart itself (an application embedding the library). With
`--no-auto-update` a member does not act on its own check, and still follows a newer member.
A member that does not update is only passed over when a newer one can take the work, and its
`upgrade.blocked` says why. Otherwise:

1. it waits until it has no request, no download or load, and is half of no split in use;
2. one member at a time: it waits while another member is draining, and among the members
   ready to update the one with the lowest node id goes first;
3. it says it is **draining** (the others stop sending it work while another member can take
   it) for 6 s, then installs the latest published release and restarts into it on the same
   address; back up, it rejoins by itself.

What it installs is the latest release of the update feed, checked as the updater checks it.
When that is not newer than what the member runs (the newer member runs a build that was never
published), or the install fails, nothing is installed: it stops draining, says so
(`upgrade.state: no_release`) and asks again half an hour later. A published release that
has no binary for the member's platform, or whose executable cannot be replaced, makes it
`blocked` with the reason. Members do not send each other binaries.

Checked by `a_published_release_updates_the_members_one_at_a_time` and
`a_published_release_and_its_switches` (`src/server/cluster/tests.rs`): two members of this
process whose feed file names a newer release wait while they have work, then run the updater
one after the other; a member alone in its cluster runs it too; one with `--no-update-check`
and one whose feed names the version it runs do not. The updater is replaced by a counter
there: no release was installed and no member restarted by a test, and no cluster of real
machines was taken through a release this way.

### Failures

A member is taken for down when a poll of it, or a request sent on to it, fails: never because
time passed since it was last heard, so a member is not shown down between two slow polls. A
poll fails at once when the machine refuses the connection (the process is gone), else after
the 3 s an answer may take on the connection kept plus the 2 s a new connection may take to
each of its addresses.

- **While something is in motion** (a request, a load, a split, a client reading the view) the
  member is polled every 2 s, as before: a member that dies is down 2 s later at most, plus
  the time above.
- **While the cluster is idle** it is found at the next heartbeat: 15 s later at most, plus the
  time above (20 s in all for a machine that vanished and has one address). The members then
  poll every member every 2 s for 30 s.
- A member that only missed a poll is polled again 2 s later, and is up again then.
- What depends on a member waits longer, as before: the other half of a split is taken for
  gone after 20 s of silence, and the requests sent on to a member end after 30 s without an
  answer to the polls. Both only exist while something is in motion, so both are counted from
  polls 2 s apart.
- A member that connects to this one, with no link to it, is shown `unreachable` while it
  connected in the last 30 s (20 s before: it now polls every 15 s when idle), then `down`.

- A member that dies while it runs a forwarded request: the request runs on the next machine
  of its plan when nothing of the answer went out; else the client gets a 502
  (`peer_unavailable`), or an error event on a stream, as with static peers. A member that
  takes a request and makes no progress with it:
  [below](#a-member-that-takes-a-request-and-produces-nothing).
- A request in flight is not ended because a poll of its member could not connect. Before, it
  was, at the first such poll: a member whose link changed between an address and reverse
  links, or failed for a moment, lost its requests though their own connections were alive.
  A member whose process is gone ends its requests' connections itself, and a machine that
  vanished is found by the 30 s above.
- The other half of a split model dies: requests in flight end with a 502
  (`split_unavailable`; before, the connection just closed), the front unloads the model, and
  the next request sets a split up again with whoever can take it then. A member that only
  stops answering (no connection breaks) is taken for gone after 20 s of silence, not at the
  first poll it misses: a loaded model is not torn down for a busy moment. The front waits
  ten seconds for the model's requests to end, and tries the unload again at every tick
  until it is done: the split stays the model's until then. (It was forgotten after the ten
  seconds whatever the unload said, and a request slower to end than that left the model
  loaded with first layers whose last ones were gone, for good.)
- The front of a split dies: the member holding the last layers ends its connections (at once
  when they break, after those 20 s when the front just falls silent) and unloads the layers
  20 s later.
- A member with another secret, or another protocol: refused, with the reason on both sides.
- A member reached over reverse links dies: the links it had parked break or grow old (60 s at
  most), nothing new comes, and it is down like any member that stops answering. A parked
  link that died without a word (a NAT that forgot it) is found out when it is taken, by the
  3 s allowed for the answer, and the next one is used.
- A member that has no descriptor left (`Too many open files`,
  [server.md](server.md#connections-and-open-files)): its cluster port stays open, and takes
  connections again when some are free. Before, the port closed at the first accept that
  failed, and no address of the member answered until it was restarted. A link it cannot open
  for that reason is not counted against the other member's address.
- `GET /health` of a member while another is down lists that one in `warnings`. Up to 0.0.28
  it never answered (it locked the down member's state twice), and from then on neither did
  any request with a key, any poll, nor any connection to the cluster port: the member was
  shown `unreachable` or `down` by the others, kept every connection made to it open until it
  had no descriptor left, and still refused requests without a key at once. Up to 0.0.27 a
  request sent on to a member that could not be connected to did the same to the member that
  sent it on (gone in 0.0.28). Such a member has to be restarted.

Checked with the released static binaries of 0.0.27 and 0.0.28 and a build of this tree, three
members on one machine in a network namespace of their own, with packets to chosen ports
dropped: a member restarted on another cluster port that nobody reaches (it holds 54
descriptors with two members asking for reverse links, 26 when linked both ways), a member
stopped with SIGSTOP, a member whose packets all vanish, a cluster port that goes silent with
links parked on it. In each state, for two and a half minutes or more, no member's count of
descriptors grew: 64 at most, and 26 again once the members reached one another. What grew
was the two cases above, and the HTTP workers held by clients that keep their connections
([server.md](server.md#connections-and-open-files)).

### A member that takes a request and produces nothing

**Is a request run on another machine when a machine fails to respond?** Yes, while nothing
of its answer was sent to the client; once part of it was, the answer ends with an error
instead of being started again (it would repeat what the client already has). In detail, for
a request that member A sends on to member B ("before": up to 0.0.28 and the commits after
it; the places are those of `src/server/peer.rs` and `src/server/mod.rs` before this change):

| what B does | before | now |
|---|---|---|
| **cannot be connected to** | the next machine of the plan is tried (`forward` returned "not reached", `Api::run` went on): 2 s per address of B. No machine left: 502 `peer_unavailable` | the same |
| **takes the connection and the request, sends no response head** (a request that is not streamed sends none before its answer is whole) | A read without a time limit (`exchange(…, None, …)`): the client waited **for ever** while B answered its polls. When B also stopped answering polls, 30 s later (`STALLED`) the connection was ended: 502 `peer_unavailable`, and **no other machine was tried** ("the request may have started there") | B says in its state what it does with each request it was sent (`work`). Never listed there for 30 s (`stall_accept`): given up. Listed and without progress for the stage's limit (below): given up. Given up means cancelled on B, and run on the **next machine** of the plan |
| **starts a stream, and no token ever comes** | **for ever**: the head and the first lines had arrived, and nothing timed the rest | given up after `stall_first` (180 s without a prompt token read or a first token; a model that loads may say nothing for `stall_load`, 1800 s): cancelled on B, and the **same stream goes on from the next machine**, with one opening |
| **stops in the middle of a stream** | **for ever** | after `stall_token` (120 s without a token): cancelled on B, and the stream ends with an **error event** in the API's shape (`peer_stalled`, 504; OpenAI: an `error` object then `[DONE]`; Anthropic: `event: error`). Not started again |
| **stops answering polls** while it runs the request | the connection was ended 30 s after the first poll that failed, and at once when a poll could not connect: 502, or an error event in a stream. No other machine | 30 s as before (not at the first poll that cannot connect: below); then the **next machine** when nothing of the answer went out, the error event otherwise |
| **its connection ends** (the process died) | 502, or an error event. No other machine | the next machine when nothing of the answer went out; else the error event |

Where "before" is, in the tree of commit `b86ab9e`: the request is sent and its head read
with no time limit at `src/server/peer.rs:2239` (`exchange(…, None, …)`, which sets the
socket's read timeout to none at `:1142`); a member not reached gives "try the next" at
`:2250`, which `Api::run` does at `src/server/mod.rs:1564` (the 502 when none is left:
`:1577`); a connection that fails once the request was sent is the 502 of `peer.rs:2256`
("not one to run again elsewhere"), `:2286` for an answer that ends early, and the error
event of a stream at `:2325`; a member silent for `STALLED` (`:58`, 30 s) has its requests'
connections ended at `:1272`. A request that runs here waits for its model and its session
without a limit (`src/server/registry.rs:831`, `:441`) and generates without one
(`src/server/openai.rs:786`). A split's link times out after `OXINFER_SPLIT_TIMEOUT`, 1800 s
(`src/server/cluster/auto.rs:56`), and its other half is taken for gone after 20 s of failed
polls (`auto.rs:709`, `src/server/cluster/mod.rs:974`).

"The next machine" is the next of the request's order ([Where a request runs](#where-a-request-runs)):
another member that has the model loaded or would load it, or the member that was asked
itself. When none is left, or `failover` machines were already given up, the client gets the
last error: a 504 `peer_stalled` for a machine that made no progress, a 502
`peer_unavailable` for one that went away.

And when it is not another member that is stuck:

| | before | now |
|---|---|---|
| **the member that was asked is itself stuck** (the model is its own: no forwarding) | **for ever**: nothing looked at a request that runs here | marked as stuck after the same limits: one warning in the log with its stage, what it waits on and what its thread last said it does; `stalled` and `waiting_on` in the status (`GET /api/web/activity`, `GET /v1/debug/threads`). When another machine of the plan can run the model and nothing was sent, the request is **handed over** to it (the thread that is stuck is left behind: nothing can end it from outside). With no such machine, or after part of the answer, it is **left to run**: a client that asks a stuck server directly still waits, for as long as its own limit says |
| **half of a split stops answering** | the worker's process gone: requests in flight end with 502 `split_unavailable`, the front unloads, the next request sets a split up again. A worker that stops answering polls: the same after 20 s. A worker that answers its polls and not the front's rows: the link's own time limit, **30 minutes** (`OXINFER_SPLIT_TIMEOUT`) | the first two as before. The third: the request on the front is marked as stuck after `stall_first` / `stall_token`, and the split is then ended as for a worker that is gone (502 `split_unavailable`, unload, set up again at the next request). Not handed over: a model that is split fits no other member |

**What counts as progress.** A chat or completion request counts its own signs of it: a stage
begun (waiting for its model, downloading, loading, reading the prompt, generating), prompt
tokens read, each token (shown or not: a thinking token, a tool call's), the bytes of a
download. A request that waits for its
model counts the progress of the requests of that model that run. Bytes that keep a stream's
connection alive (`: waiting: m is busy`, `event: ping`) are not progress by themselves: what
A goes by is what B says of the request in its state, which A reads at each poll (every 2 s
while a request is in flight): `work[]` with `origin` (the name A gave the request), `stage`,
`tokens` and `idle_ms`, the time since the request's last sign of progress as B counts it.
The part of an answer that arrived is progress too. The other kinds of request (images,
whose steps can take minutes on a CPU; embeddings, transcription, speech, OCR, depth,
isolation, which report nothing while they compute) are not timed: they are only given up
when B never lists them, or stops answering.

| option (`key=value`, flag) | default | |
|---|---|---|
| `stall_accept`, `--stall-accept S` | 30 | seconds a request sent on may stay unlisted on the machine it was sent to |
| `stall_first`, `--stall-first S` | 180 | seconds without progress before the first token (the model loaded) |
| `stall_token`, `--stall-token S` | 120 | seconds between two tokens |
| `stall_load`, `--stall-load S` | 1800 | seconds a download or a load may report nothing new (a load reports nothing while it reads the weights) |
| `failover`, `--failover N` | 2 | how many more machines a request is tried on after one made no progress; `0`: none, the request ends with the error |
| `suspect`, `--suspect S` | 60 | seconds a machine that made no progress is avoided |

`0` or `off` turns a limit off. None of them limits a request's whole time: a generation that
goes on producing tokens is never cut, and a client's own time limit stays the client's.

**The opening of a stream is held back.** So that a stream can go on from another machine,
the member that passes it on (or runs it, when another machine could take it) sends comment
lines, pings and progress events as they come, and keeps the opening that carries no text (a
chat completion's first chunk with the role alone, Anthropic's `message_start`) until the
first event that is part of the answer. A client sees the role chunk just before the first
token instead of at once. A stream that could go nowhere else (one machine has the model) is
passed on as before.

**A machine that made no progress is suspect.** Requests avoid it while another machine can
take them, for `suspect` seconds, twice as long each time in a row (up to 16 times); it stays
last in a request's order, so it is still what a request falls back on. It is trusted again
as soon as its state shows that it generates tokens again, or a request sent to it is
answered. `cluster.members[].suspect` of `GET /v1/cluster` is `{why, secs_left, strikes}`
(null otherwise); for the member itself, `{models: {ID: {…}}}`: the models whose requests
made no progress on it and were handed over, which it avoids for itself in the same way. One
line of the log per machine given up, and one per attempt after the first.

**`GET /v1/debug/threads`** (an admin's: the server's key, an admin key, or the machine
itself) lists the requests in flight (stage, `idle` seconds since the last progress,
`waiting_on`, `stalled`) and what the server's threads last said they do (`thread`, `doing`,
`secs`: a request's method and path, a member being polled or waited for, a request's
stream). It reads nothing but the request list and the threads' own notes, and is answered
before anything that reads the models' or the members' state: it answers while those are
stuck. No prompt, key or secret is in it.

**Locks.** After the `GET /health` fault ([Failures](#failures): a lock taken twice by one
thread, which `std::sync::Mutex` never gives back), every place where the server's state is
locked in `src/server/peer.rs`, `src/server/cluster/`, `src/server/registry.rs` and
`src/server/mod.rs` was read for a call that locks again (a script listed the calls made
while a lock is held; they were then read by hand). No other lock taken twice by one thread
was found. Found and changed:

- the lock of a split's last layers is held for the whole of their load (seconds when the
  file is mapped, minutes when it is read cold), and was waited for, under the lock of the
  cluster's automatic state, by what writes a member's own state (`tails[]`): for as long as
  a member loaded last layers it answered no poll (its state is the answer), planned no
  request (a plan reads it, under the lock that orders plans) and could not say what memory
  it had free. A load longer than 30 s would have had the other members end the requests
  they had sent it. The layers' lock is now never waited for by what only reads;
- the same automatic state was locked while the models' list was read (two locks held where
  one is enough);
- a request sent on a connection kept from an earlier one is sent again, on a new connection,
  when the first fails before the response's head (the member may have closed a connection
  it kept). That was also done when the connection had been ended on purpose, because the
  member had stopped answering its polls: a member that still took connections was sent the
  request a second time. (Read from the code; with the watch above, which ends the connection
  of a member that does answer, the tests ran into it at once.) It is now sent again only
  when it was not ended on purpose.

In the tests, the server's state is locked through one function that panics, saying where it
was called from, when a lock is not had after a minute: a lock taken twice, or two threads
each waiting for the other's, ends a test with the place instead of hanging it
(`a_lock_taken_twice_is_found`). Not in a release build, where a lock is a plain lock.

**What is not done.** A thread that is stuck is not ended: it keeps what it holds (a session
of its model; the model itself for a model that runs one request at a time), and the member
goes on listing the model as loaded. A request that is stuck with part of its answer sent, or
on a server alone, is not ended either. A member of a release before this says nothing of its
requests (`work`): requests sent to it are watched only by its polls, as before. A model so
slow that a token takes longer than `stall_token` (or its first one longer than
`stall_first` after the prompt's last report) is taken as stuck: raise the limits for it.

**On the cluster this was written after** (0.0.28: a member held the last 90 GB of a split
model, loaded a 55.6 GB model beside them on 121 GB, and from then on answered no request
with a key while its process slept): where its threads were waiting was **not established**
(no debugger could be attached, and the member was restarted). What is known to have that
shape is the `GET /health` fault of 0.0.28 ([Failures](#failures)), which its log neither
shows nor rules out. With this change: the 55.6 GB model would not have been loaded there
(the memory rule under [Where a model goes](#where-a-model-goes): the request goes to a member
with room, or is refused with a 507); a request sent on to that member and left at no token
would have been cancelled there after 180 s (30 s if the member never listed it, 30 s after
its polls stopped being answered) and run on another member that lists the model; a client
that asked the member directly would still have waited, with one warning in the member's log
saying at which stage and in which thread, and `GET /v1/debug/threads` to ask it where.

Checked by `src/server/cluster/stall_tests.rs` (three members of one process, a tiny chat
model, limits of 2 to 3 s, a hook of the tests that stops a generation at a chosen point):
a member that stops before the first token is passed over for a request that is not
streamed, an OpenAI stream and an Anthropic stream (one opening each, no error), is shown
suspect with the reason, is not sent the next request, and is trusted again once it answers a
request of its own; a member that never lists the request is passed over while it stays up;
a member that stops after two tokens ends both kinds of stream with their error event, and
the third member loads nothing; tokens 500 ms apart for longer than every limit, and a load
of 5 s, are not cut; a request stuck on the member that was asked is marked and listed by
`GET /v1/debug/threads` (without its prompt), goes on when the engine does, and with a second
member that lists the model is handed over, whole and streamed. The tests of that file run
one at a time: with limits of 1.5 s and all seven at once, two of them failed in two runs out
of two, a tiny model's first token having taken longer than the limit beside the others (why
it did was not looked into). On a busy machine (a DGX Spark, 20 cores, December 17): beside
120 spinning processes (load 85 to 130) the eleven tests passed in three runs of the file
alone (117 to 119 s) and in two runs of the whole library suite with a 35 GB model decoding
on the device as well (1135 of 1135 tests, 284 and 294 s), as in five runs of the suite
beside builds, 40 spinning processes or nothing; no run failed or stopped. What such a run
looks like at its end: 1087 tests report in the first 75 s, then these eleven one after the
other for 115 s (each holds one of the harness's threads while it waits its turn, which
with the slow CUDA tests leaves few for the tests that sort last: `vulkan::`, `whisper::`),
then, when the driver's kernel cache is cold (a first run on a machine, a `HOME` of its own),
`cuda::tests::ggml_matvec_and_gemm_match_definition` alone for 150 s more without a line:
337 to 348 s in all against 134 s. A request of these tests that gets no end of an answer
fails after 300 s with what came (it waited for good, and the ten other tests behind it).
Not checked: real machines, a real engine that stops (the hook
stands for it), static peers (`--peer`: the same code, no test), images, a split whose worker
answers polls and no rows, more than one machine given up for one request, and Windows.

### What was checked

In the tests (`src/server/cluster/`: servers of one process on loopback ports, tiny random
checkpoints on the CPU, intervals shortened):

- the derivation: two machines with one secret derive one CA, another secret another; two
  members authenticate each other and nothing derived from the secret is on the wire; a node
  with another secret is refused, and both ends say why; a client that does not speak TLS gets
  nothing;
- a node joins by one member's address and secret; a third joins the second and the first
  learns of it; every address is measured (round trip, throughput) and one preferred; the
  members' own endpoints refuse clients; a member that stops is shown down and, started again
  on its state directory, is the same node and up again; a member that leaves is forgotten and
  stays so; a wrong secret changes nothing; a server that takes no part writes no state;
- one member per state directory (`a_second_server_on_a_state_directory_stays_out`, and
  `a_second_process_on_a_state_directory_stays_out` of `tests/cluster_processes.rs` with
  `oxinfer serve` processes): beside a member of a cluster of two, a server started on its
  state directory with no cluster flag waits for the lock, takes no part (a node id of its own,
  no cluster port, `in_use`, one line in its log), answers a chat request, is not made a member
  by `enable`, `secret` or `join`, and the directory's files are the same bytes afterwards; with
  `cluster` or `join` it does not start; the two members see only each other throughout. Once
  the member has ended (stopped; killed, for the process), the server that stayed out is made
  the member by `enable`, and a server started with no flag is the member, the same node, and
  seen up again. A member that holds no lock, as an older release
  (`a_member_without_the_lock_is_found_at_its_port`), is found by its answer at the cluster port
  of the state file: the same outcomes, and the state file as it was. The lock itself
  (`one_claim_of_a_directory`): held, waited for as long as said, free when the holder's handle
  closes, and a lock file left behind holds nobody. Not tried: Windows and macOS (the lock is
  the standard library's, as for the downloads), an update that restarts a real member, and a
  file system without locks (the server then says so and runs as before);
- a server that holds a cluster's secret and has met nobody is told a member's address
  (`connect_to_an_address`): it names the member that answered, the two see each other up, and
  the address is in its state file; an address nothing answers at, a server with another
  secret and its own address are errors that change nothing; a user key and another member
  are refused. The `oxinfer cluster connect` command was run by hand between two servers of
  one machine on loopback ports (an address nothing answers at: the error, exit status 1; a
  member's HTTP address, then its cluster port: the member's name and node id, the address in
  the state file, both up in `cluster status`); the GUI's field was not clicked;
- a member whose cluster port is taken when it starts again (`a_member_whose_cluster_port_changed`,
  three servers of one process; the port is held by a listener that closes what it accepts):
  it listens on another port, and the two others show it up at the new port 1.2 s after the
  start began (four runs, 1.21 to 1.25 s, 1 s of which is the tests' wait for the old port),
  drop its address on the old one, which does not come back through the other member, and
  write the new one alone to their state files;
- a start that ends early (`a_start_that_ends_early_keeps_the_members`, three servers of one
  process): the member's cluster port and its HTTP port are both held, the start takes another
  cluster port and fails at the HTTP port; the state file then has the new port, `moved`, and
  both members, and the start after it listens there and is up for the others, after which
  the file no longer says `moved`. Before the change, the same steps: the file had no member
  after the start that failed, and the member was still down for the others 120 s after the
  next start (on a cluster of five members of 0.0.27, a member was seen in that state for
  more than an hour; its own log was not available to say how it got there). Then all
  three stop; the member starts first, on a third port, and the others only after longer than
  a remembered address is tried for (2 s with the tests' timing): it still lists both as
  looked for, and meets them when they are back. A member of the file that is looked for is
  no longer once `forget` named it;
- `the_cluster_port_is_waited_for`: a port let go 0.2 s into the start is listened on again;
  held for longer than the wait it is another, which is the one in the state file and the one
  of the next start although the first is free again. `a_full_address_list_makes_room`: a
  member with 16 addresses, 15 of which do not answer, takes no seventeenth from another
  member; an address it lists, one it is reached at and one it connects from each take the
  place of the one that failed most, never of the one in use;
- by hand, three `oxinfer serve` processes of one machine on `0.0.0.0` (x86-64 Linux, one
  run): one was frozen (`SIGSTOP`: it holds its ports as a server that is slow to end does);
  a start beside it waited 5.0 s, printed the warning above, took port 18502 for 18501 and
  ended with `bind 0.0.0.0:18500: Address already in use`; the state file then held port
  18502, `moved`, and both members; the frozen one killed, the next start listened on 18502
  and the two others showed it up 1.1 s after its HTTP port answered, at its two addresses on
  18502 and none on 18501, one of them logging `listens on port 18502 now, not 18501`; a key
  then made on that member was in the two others' lists 2 s later (not looked at sooner).
  `oxinfer cluster connect` and `join` were run there from the machine without a key (status
  0; in a second run also against the member started with `--api-key`), with an address
  nothing answers at and from the machine's LAN address (the server's error, status 1 each).
  Not checked: more than
  three members, two real machines, a member with addresses that time out instead of refusing
  (a NAT's, another network's: each is tried for up to 2 s; when something else accepts the
  connection and says nothing, for the handshake's 8 s: with such a listener on the old port
  the test above took 8.5 s in one run, a poll being in that handshake when the member came
  back), members of 0.0.27 or 0.0.28 beside the changed
  one (they take the new port as before and keep the old addresses; read from the code), and
  a member that changes port twice while another member is away;
- members on changed ports seen from a member that restarts
  (`members_on_changed_ports_seen_from_a_member_that_restarts`, four servers of one process):
  two members that behave as 0.0.27 (they send no state with their polls), one that can be
  dialed and one that cannot, and a current one that cannot; all three change port while the
  fourth runs, then again while it is stopped, and it starts on a state file with their old
  addresses: each time it uses the first at the address its connections come from and the two
  others over their reverse links, shows their versions, and holds none of the old addresses.
  A fifth member that takes no connection and opens no reverse link is shown unreachable with
  its version. The first three steps also pass on the cluster code of 0.0.28 (run once, with
  the checks of the dropped addresses and of the fifth member taken out): what was seen on a
  cluster of five, where a 0.0.28 member showed two 0.0.27 members on changed ports as
  unreachable without an address, is not reproduced by this, and its cause is not established
  (the farewell above is the one mechanism found that keeps a member that connects from
  getting a link);
- an address a member was only seen to connect from (`an_address_only_seen_is_not_passed_on`:
  a holder of the secret that connects and names a port nothing listens on) is tried by the
  member that saw it, which shows the member unreachable and asks it for reverse links, and is
  in nothing that member tells a third one, which never hears of it; marked as a completed
  handshake marks it, it is passed on; a node that listens on every address lists one it was
  seen at only when a member names it with the node's cluster port. Not checked: a real NAT,
  and the handshake that clears the mark on an address the member does not list itself (on
  loopback a member always lists the address it is seen at);
- a model only another member lists is run there (complete and streamed replies); a model two
  members list goes to the one whose memory it fits in; the load's counters reach the others;
- members of two versions work together and the newer one takes the load; the older one says
  why it does not update when it may not; when it may, the other member sees it draining
  before the updater runs, once; when nothing newer is published it stops draining; a member
  whose protocol range does not overlap is refused with the message, one whose range is wider
  joins;
- a model that fits neither of two members is split by itself, and two replies (24 tokens
  each, with their log-probabilities) are equal to those of one machine holding the whole
  model; the view shows it once with both members; asked of the member that holds the last
  layers, the request is answered by the front; the other half stops: the next request gets an
  error within the time allowed, and the model is unloaded; the member comes back and the
  split works again; the front unloads and the last layers are let go;
- an engine of the process given a link by `Api::cluster_split` answers two turns with the
  tokens and the log-probability bits of the whole model, and the member lets go of the last
  layers when the engine is gone;
- the order of preference (`ranking` in `src/server/peer.rs`): versions, files, room, a member
  the model cannot fit in, a draining one, and the placement's order before those among the
  members that would load the model;
- the placement (`src/server/cluster/place_tests.rs`: the scorer alone, over made-up members
  modelled on two machines of 121 GB on a fast link, a Mac, a PC with a 48 GB card and slow
  RAM, a machine behind another network; the figures are plausible, not measured, and what
  is asserted is the choice and that the line names it): a model that fits a GPU on a member
  without its files and a CPU on the member that has them stays with the files for a
  request, goes to the GPU for a load by hand, and for a request too when the other member is
  very slow; of two members with the files, the discrete GPU takes a bf16 model and the Mac a
  GGUF, a model larger than the card, and a `device=cpu` one; a 181 GB model is split across
  the two machines of the fast link from each of the five members, with the member asked in
  front when it is one of the two and the lower node id otherwise, and across the far member
  only when the other machine lacks the files; a slow PC that holds it whole loses to that
  pair and wins against a pair on the slow link, and against the fast pair when it is about
  as fast; the share of a split from the two memories, then the speeds, and the layer for a
  share; a load in progress and idle or busy models counted in a member's room; a loaded
  model and a load in progress before anything else, a draining member last; the same
  placement from every member, and with every figure moved by 3% forty times; a small model
  on the member asked, else the nearest that has it, never a download while a member has it,
  and passed on by a member too slow for it; an image model on the GPU; members that publish
  neither rates nor links; a pair that needs a download shown and not chosen;
- a split whose pair the member asked is not part of
  (`a_split_goes_to_the_pair_with_the_best_link`: three members list a model none holds, and
  the first one's links to the other two are said to be slow, 40 ms and 1 MB/s, by a switch of
  the tests, since the members are on one machine): asked of the first, the placement names
  the other two over the link they measured, with the lower node id in front, and the first
  one's own pairs behind; each of the other two puts itself in front; a request to the first
  is answered by that pair, the first loads nothing and holds no layers; a load by hand asked
  of the first goes to the front;
- a split cut by memory (`a_split_is_cut_by_the_members_memory`: a model said to take 1 GB,
  one member that gives 0.3 GB and one that gives 0.9 GB): asked of the first, it is in front
  with one layer of four and the other holds three; asked of the second after an unload, the
  second is in front with three; both replies (16 tokens, with their log-probabilities) are
  those of one machine holding the whole model. The cut by the bytes of each layer (GLM-5.3)
  is checked as arithmetic only (`share_cut`), not on a checkpoint;
- the models of the cluster (`the_models_of_the_cluster_from_any_member`): from a member that
  has neither, a model another member lists and two that are only in that member's cache are
  in the list with where they are, their kind and where they would load; `/v1/models` is as
  before; a request for a cache-only model asked of the first member is listed and run by the
  member that has it (a repo whose weights are not real: the load fails there, which is how
  the test knows where it went); a load by hand of the other cache-only model, asked of the
  first member, goes to the member that has the files and says so, with the first member
  second as a download (the test stops there: that repo is on no hub, and whether its load
  then ends well depends on the network); a model both list, that fits one member's memory and not the asked
  one's, is loaded on the other, reported so, answers a chat request through the member that
  was asked, and is unloaded through it; a path only the asked member is known to have stays
  there, and the member named instead is taken; an unknown member and an unknown model are
  errors; a download of what a member has is refused with the member's name, and the
  refusals of a member a download or a cancel was sent to come back with its name; the
  members' own endpoints refuse a client of the HTTP port; a server with an API key refuses
  all of it without the key; a server on `0.0.0.0` without a key refuses every change, for
  itself and for another member, shows the list, and loads what another member's operator
  asks of it over the link;
- a model two members list and that fits neither (`a_model_is_split_where_its_files_are`),
  beside a member that could hold it whole and does not list it: a load by hand asked of one
  of the two is reported as a split and sets one up; the third member shows it as split and
  its requests for it are answered; unloaded through the third member, the last layers are
  let go; a request for the same files under another name sets a split up too. (The members
  of the test read one disk, so the third member does have the path and may be given the last
  layers: the test takes either.);
- reverse links, with a member whose cluster port takes no connection (a switch of the tests:
  the port accepts and closes at once, while the member connects out as usual). It joins
  through the other member, and each shows the other up; the other member has no working
  address for it, lists the reverse path as the link in use with a round trip, a throughput
  and a cost, and the resolver's cost and distance exist for it; 24 requests in a row over
  reverse links are all answered (four are parked at a time); a chat request for a model only
  the unreachable member has is run there, whole and streamed; the port opened, an address
  becomes the link in use and both sides let the reverse links go; closed again, they come
  back and a request is forwarded again; the member stopped, it is shown down and has no
  cost; the connections that ended are no longer held;
- a node holding the secret, with a key of its own, that parks reverse links while naming
  another member's node id in its hello, and answers whatever it is asked: its links are kept
  under its own node id, it is asked things over them (as the member it is), and 24 requests
  in a row to the member it named are all answered by that member;
- a member told to speak protocol 1 only (the same build, not an older binary): behind the
  closed port it is shown `unreachable` with the reason, and no reverse link is asked for or
  opened in either direction;
  its port opened, the two work together; a member behind the closed port gets no reverse
  link asked by a protocol 1 member either;
- an engine of the process split with a member that is reached over reverse links only: the
  same tokens and log-probability bits as the whole model.

- the pace of the polls (`src/server/cluster/tests.rs`, with a fast interval of 150 ms):
  forty polls of a member are made by one thread, and a dozen probes and connections start
  at most two threads; a member that leaves is no longer polled, and gets a thread again when
  it is back (`a_poll_starts_no_thread`); with nothing in motion the interval reaches the
  idle one (2 s there), one to three polls are made in one and a half such intervals, neither
  member is seen down at any look in between (one every 25 ms), a client that reads one member's view
  brings its fast interval back in less than half an idle interval and leaves the other
  member's alone (`an_idle_cluster_slows_down_and_wakes`); a model loaded on one member by a
  request to it is known loaded on the other within a second, the next polls being more than
  3 s away when it was asked; the first request after a quiet time, for a model both list
  and one has loaded, goes to that one, the member asked having polled it first
  (`a_change_is_told_at_once`); a member stopped while the cluster is idle is down for the
  other within the idle interval plus a second, and polled fast again
  (`a_member_that_dies_while_idle`); a member told to behave as a release from before (the
  same build: it tells nothing and polls every 150 ms) and a current one go on polling each
  other at the fast interval, a request for a model only the older one has is run there and
  known loaded within a second, and neither tells the other anything at once
  (`a_member_from_before_the_push`). By hand, a server built from the commit before this
  (oxinfer 0.0.27 with two later commits) and a current one, joined on loopback ports for
  100 s: each showed the other up, and the current one polled the older one every 2 s
  (`poll_ms: 2000`, 15 polls in 30 s). Not checked: a released 0.0.27 binary, a member behind a
  NAT whose last address stops answering while the cluster is idle (it is asked for reverse
  links in the answer to its own next poll, up to 15 s later), the 3 s and 2 s a vanished
  machine takes to fail (on loopback a stopped server refuses at once), and three or more
  members at the idle interval.

Reverse links were not tried through a real NAT, nor between machines, nor on a network with
latency or loss: only on loopback, where a connection that fails does so at once instead of
timing out. Without a test: a parked link that dies silently (the 3 s for the take's answer),
a NAT that forgets an idle connection in less than the 60 s a link may wait, an oxinfer 0.0.26
or older binary as the other member, a member that exhausts its parked links faster than they
are replaced over a slow path, that an unreachable member is kept in the map for as long as it
connects, and two members that cannot dial each other.

Without a test of their own: the two give-ups after two minutes, the 20 s of silence before a
split's other half is taken for gone, two members deciding at once to be the front, and the
update itself (the tests stop at the updater being called: no release was installed by a
cluster). Of the models of a cluster: a download that runs on another member (the tests fetch
nothing: they stop at the refusals, and one real download was followed by hand between two
servers of one machine, below), the order of the members a download goes to, the request for
a cache-only model that fits no member that has it (the order was changed for it and is not
exercised), and a load of a cache-only model that ends well through another member (every load
of a repo id asks the hub, and the tests' repos are on none). The members of a test read one
disk, so "the files are on that member only" is only real for what is in a cache directory.

By hand, between two `oxinfer web` processes of one machine (x86-64 Linux, loopback ports,
a cache directory each, the second joined with `--join`): the first one's list showed a tiny
chat checkpoint that was only in the second's cache, with the second as its place; a path
loaded by hand stayed on the member asked, and went to the other when it was named; a chat
request through the first was answered by the model loaded on the second, and an unload
through the first unloaded it there; `sentence-transformers/all-MiniLM-L6-v2` (91 MB), asked
of the first to be downloaded to the second, was fetched there, its progress read from the
first every second (`planning`, `downloading` with bytes and rate, `done`), after which a
second download without a member was refused with the member's name, and an embedding request
for it through the first, with nobody listing it, was listed, loaded and answered by the
second. The same was done through the web GUI in a headless browser
([web.md](web.md#models-in-a-cluster)).

None of this ran on a cluster of real machines: not the five-member one this was written for,
no model of real size, no split model outside the tests, no member behind another network.
What ran since on two Sparks and on four machines of one LAN is in the next two sections.

### On two Sparks

The two DGX Sparks of this page, each running `oxinfer web --listen 0.0.0.0:8080 --cluster
--idle-unload 0 --model glm=…/GLM-5.3-Flash-Q4_K-00001-of-00002.gguf,device=cpu` (the second
one a small model as well, `llama=bartowski/Llama-3.2-1B-Instruct-GGUF:Q4_K_M,device=cpu`), the
first joined to the second once, with `--join 10.100.80.2:8085` and the secret in a file (on
port 8085 at first; the servers were then moved to 8080 and kept their cluster port, 8086).
One evening, one run of each thing unless a range is given.

- **Joining, and the map.** Given the other's HTTP address on the direct link, the node found
  its cluster port and, within 25 s, its four addresses:

  | address of the other Spark | | round trip | burst through the link | MTU | link speed |
  |---|---|---|---|---|---|
  | `10.100.80.2` (first 200 Gb/s port) | in use at three starts of four | 31-243 us | 1.0-2.2 GB/s | 1500 | 200 Gb/s |
  | `10.100.81.2` (second port) | in use at one | 31-150 us | 0.94-1.5 GB/s | 1500 | 200 Gb/s |
  | `192.168.0.51` (Wi-Fi) | | 2.6-3.1 ms | 7.5-8.3 MB/s | 1500 | not reported |
  | `172.17.0.1` (Docker's bridge, which both machines have) | refused: `this node itself` | | | | |

  (Four starts; a burst is 32 MB of TLS on one connection.) The address in use was a
  direct-link one every time; the two ports measure alike, and which one won changed from one
  start to another. Given the Wi-Fi address to join at, earlier that evening, the node could
  not: the access point carried nothing between the two machines then (`ping` and HTTP timed
  out), and it said the member `does not answer yet`. Minutes later the same address answered
  the probes, as the table shows.
- **A restart.** Both servers were stopped and started again several times (new builds) without
  `--join`: each time they were members of each other again within the 25 s before the first
  look.
- **A small model routed.** `llama`, listed on the second Spark only and asked of the first:
  answered (`Red, Blue, Green`) in 1.10 s the first time, with the load on the other machine,
  and in 1.23 s later.
- **A small automatic split.** Llama-3.2-1B `Q4_K_M` (0.81 GB) with `--memory-gb 0.6` on both
  members: layers 0..8 on the Spark that was asked, 8..16 on the other. Two replies at
  temperature 0 (120 and 32 tokens) have the text of the whole model's on one Spark. Their
  log-probabilities were **not** the whole model's (they differed by up to 0.06); all 120 of
  the first reply were those of the same model split by hand with a `split-worker`. So the
  cluster's split computed what a split-worker's did, and both were wrong: a bug of the split
  itself on the CPU with quantized weights, found and fixed afterwards (the cause and what was
  checked then: [below](#the-kernels-of-a-pass)). The fixed build was not run through this
  cluster.
- **GLM-5.3-Flash `Q4_K` (181.4 GB)**, asked of the first Spark through
  `/v1/chat/completions`: the log says `glm fits no member whole (181.4 GB): layers 0..24 here
  (91.2 GB), 24..45 on member bd492c81 (90.2 GB)`, each side read its half in a second (both
  files were in the page cache from the split that ran before: not a cold start), and the
  first reply (24 prompt tokens, 51 reply tokens) came 10.1 s after the request, a second turn
  in 5.5 s. The two replies are those the same questions got half an hour earlier from
  the split set up by hand (`split=10.100.80.2:8092` and a `split-worker`, the build of the
  night before): the same 51 and 32 tokens, the same log-probabilities and the same five most
  likely tokens at each. Asked of the second Spark, which holds the last layers, the request
  went to the first and got the same replies (8.1 s and 5.5 s). The build left running was
  asked once more after its last restart: the same replies again, to the same bits.
- **Speed.** Decoding at 7.1 tokens/s over a reply of 300 tokens (the request's own rate, the
  member's `load.tokens_per_sec` and the Cluster page said 7.1, 7.1 and 7.2), the model's best
  7.3. With `split_chat --cluster` (the engine in its own process, the last layers inside the
  other Spark's server, over the cluster's links): 7.14 to 7.25 tokens/s over five replies,
  the prompts at 22.3-22.5 tokens/s (75 and 76 tokens) and 36.0 (341 tokens). The
  `split-worker` run of the night before: 7.05 to 7.21, 21.5-22.2 and 33.4; a `split-worker`
  run made minutes after the cluster's: 6.86 to 7.26, 21.8 and 31.3. Mutual TLS on the link
  costs nothing that shows here.
- **The bits of a split-worker.** What `split_chat --save` writes (each token and the bits of
  the log-probabilities of the five most likely ones) is identical, file for file, between the
  run over the cluster's links, a `split-worker` run of this build and a `split-worker` run of
  the night before's binaries, all three within twenty minutes: replies of 90, 37, 22 and 98
  tokens.
- **Not the files of the night before.** None of those three is identical to the files the same
  questions gave the night before with the same binaries, files and machines
  (`real-split-*.turn*`): the token ids agree for the first 32, 12 and 17 tokens of three
  replies and for the two replies of the tool conversation entirely (22 and 98 tokens), but
  the log-probabilities differ from the first token on, by up to 0.22. What changed between
  the two was the prompt: `split_chat` then used the engine's default system prompt, which
  says the local date, the earlier files were written between 22:43 and 22:56 and the later
  ones after midnight. Checked on the build left running, through `/v1/chat/completions` with
  that system prompt given as a system message: with `2026-11-29 Sunday` in it the plain
  conversation's two replies (99 and 37 tokens) have the log-probabilities of the earlier
  files, to the bit, for the chosen token and the five most likely at every position; with
  `2026-11-30 Monday`, those of the later files (90 and 37 tokens), and none of the earlier
  ones'. The first reply of the 29th was asked for twice, the second time with 75 of its 76
  prompt tokens from the cache: the same bits. (Through the server only the plain
  conversation was asked again; `split_chat`, which now has a system prompt without a date,
  wrote all five files again when given that evening's:
  [below](#glm-53-flash-at-4-bits).)
- **The Cluster page**, rendered in headless Chrome from the first Spark during a GLM request:
  2 of 2 up; 2 x cuda NVIDIA GB10 (what the machines have: both models were loaded with
  `device=cpu`, which the members' rows say); `glm` once, split, with the first layers on one
  and the rest on the other; 7.2 tokens/s now; the four links with the direct one in use. It
  showed the front's half as 9 MB (the first file of the GGUF) and the memory as 233 GB free
  of 261 GB: the first was a bug, fixed since (in the build left running the front counts its
  91.2 GB and has 13.4 GB left for models); the second is what Linux reports with 181 GB of mapped weights resident (it counts them as
  reclaimable), which is why the page and the resolver go by the memory left for models
  (14 GB on the member that held the last layers).
- **Found by these runs and fixed** (none of them had shown in the tests): a member's own
  requests filled the log; a size taken from the first file of a GGUF in several; a member
  that connects but cannot be reached (`split_chat`) had its split ended by the other side,
  which took it for down; such processes stayed in the map and in the state file after they
  were gone.

Not checked on the Sparks: a member or half of a split dying (the tests only; the nearest was
the bug above, where the front reported `the worker failed at position 0`), members of two
versions and an update, a cold load of GLM-5.3-Flash through the cluster, a split on the GPUs,
the page's join form and buttons, and anything with more than two machines.

### On four machines of one LAN

A cluster made for the test, of one `oxinfer serve` on each of four machines, beside the
servers those machines run (it never knew of them): each process with a state directory, a
model cache and a `HOME` of its own in a scratch directory, the test's own secret (made by the
first member, copied to the others over SSH and given as `--cluster-secret @FILE`), its HTTP
port on loopback (the requests were made on each machine) and its cluster port on all
addresses. One build of one commit (`--profile ci`), `--no-update-check --no-auto-update
--learn-dir none`, the default intervals (not `OXINFER_CLUSTER_FAST`: every member measured
its CPU and its GPU itself). Qwen3.5-0.8B (1.8 GB) and Qwen3.5-4B (9.3 GB, bf16) were fetched
anonymously on each machine. One morning; one run of each thing unless a range is given.

| member | machine | GPU, and the bandwidth the member measured | network |
|---|---|---|---|
| mizuki | x86-64, 64 threads, 125 GB | RTX 5080 16 GB: 816 GB/s (815 to 821 over the morning) | wired, 1 Gb/s, its own subnet, routed to the others |
| shiro | x86-64, 192 threads, 251 GB | RTX PRO 6000 96 GB: 1472 GB/s | wired, 1 Gb/s |
| Mac | Mac Studio, M3 Ultra, 96 GB | 784 GB/s | wired |
| spark | DGX Spark (GB10), 121 GB | 245 GB/s | Wi-Fi |

The round trips by `ping` were 14 to 88 ms from mizuki and the Spark to the others, 3 to 5 ms
between the Mac and shiro: what the members measured is in line (below).

- **Joining over the LAN.** The three others joined mizuki by its address
  (`--join 192.168.88.24:18711`): each saw it up within the 10 s before the first look, and
  all four saw each other up. The links they measured: mizuki to
  the Mac 19.5 ms and 0.56 MB/s, to shiro 26.8 ms and 0.66 MB/s; shiro to the Mac 4.3 ms and
  17.9 MB/s; the links to and from the Spark (Wi-Fi) 16 to 199 ms and 0.2 to 1.6 MB/s. (Over 20 ms of round
  trip a burst is 512 KB, which says little of the link's rate.) Every machine's `172.17.0.1`
  (Docker's bridge) was refused or timed out, and so were shiro's link-local address and the
  Spark's direct-link ones, as expected from another network.
- **The Mac could not dial its own network.** Its member got `No route to host` (os error 65)
  from 192.168.0.25 and 192.168.0.51, which `nc` reached from the Mac, and which the same
  binary reached from an SSH session but not when started detached as the member was: macOS's
  local network privacy, by all appearances (not looked into further). It reached mizuki,
  on another subnet. The others said `cannot dial this node: keeping reverse links open to
  it`, and everything below between the Mac and shiro or the Spark went over reverse links.
- **Placement.** `oxinfer cluster place Qwen/Qwen3.5-4B`, asked of mizuki once each GPU had run
  a model: `shiro (cuda, measured 1472 GB/s): est. 135 tok/s`, then mizuki 85 (`reference`),
  the Mac 59 and the Spark 29 (`measured`); asked of the Spark and of the Mac, the same order.
  For Qwen3.5-0.8B (class `small`) the member asked came first, as designed.
- **The estimates against the runs** (tokens per second; 1,024-token greedy answers to one
  story prompt; "default" is what the server and the CLI do, which on Qwen3.5 drafts with the
  model's own MTP layer, 1.86 to 1.96 tokens a forward here; "plain" is `--no-draft`; the
  server's figure is `load.models.ID.peak_tokens_per_sec`, the others the CLI's decode rate):

  | member | 0.8B est. | 0.8B seen (server) | 4B est. | 4B default | 4B plain |
  |---|---|---|---|---|---|
  | mizuki | 312 | 372 (+19%; 374 plain) | 84.6 | 105 server, 103 CLI (+22% to 24%) | 89.9 (+6%) |
  | shiro | 419 | 504 (+20%) | 135 | 157 server and CLI (+16%) | 144 (+7%) |
  | Mac | 283 | 317 (+12%) | 59.1 | 77 twice (+30%); later 58, 45 and 53 | 73.5 (+25%) |
  | spark | 131 | 158 (+21%) | 28.6 | 35.3 and 35.6 CLI (+24%) | not run |

  (The Mac's later runs were made while another job used 31 of its cores; the 77 before it
  started.) So the order was right everywhere, and the estimates are low: for plain decoding
  on the discrete NVIDIA cards by 6% to 7% with the 4B, on the M3 Ultra by 25%; the 0.8B by
  12% to 21% everywhere; the MTP draft, which the estimate does not count, adds 9% to 17% to
  the 4B on CUDA. Nothing was changed for it: the members' ratios, which decide a move, were
  within 12% of the runs', and a move asks for twice the speed.
- **A request sent to a member that loads the model.** With the 4B loaded on the Mac and
  idle, a request asked of the Mac went to mizuki, which loaded its own copy (5.6 s) and
  answered (16.7 s with the load): by the estimates it would end there in 29.6 s with the
  load, on the Mac in 33.8 s, and those fall in steps of 25% that differ by one (36 and 37),
  so the sooner one was taken, as designed ([Where a request runs](#where-a-request-runs)).
  Figures 14% apart can be a step apart when a boundary falls between them.
- **A loaded model moves to a faster member.** The 4B loaded by hand on the Mac at 02:42:10,
  nothing asked of it, mizuki and shiro taking models on request: at 02:44:12 the Mac logged
  `q4b moves to shiro, which runs it much faster (135 tok/s there, 59 here: 19 s saved on 2000
  tokens for a load of 6 s; …)`, shiro loaded it in 2.9 s, the Mac unloaded its copy at
  02:44:16 (`loaded there, unloaded here`), and a request asked of the Mac then was answered
  by shiro (1,024 tokens in 7.2 s). mizuki (1.4 times the Mac by the estimates) was not a
  candidate. Nothing moved back.
- **Waiting requests move on to a new copy.** The Spark listed nothing and took no model on
  request; the Mac listed Qwen3.5-0.8B with `parallel=1`; mizuki and shiro took nothing on
  request. 40 requests of 1,000 tokens at once to the Spark, all sent on to the Mac; 1 s later,
  with 19 waiting there, mizuki loaded a copy by hand (1.8 s). All 40 were answered, in 6.3 to
  76.3 s: the Spark sent 40 to the Mac and none to mizuki, the Mac sent 35 on to mizuki
  (`it would start here in about 18 s and end in 20 s; there in 3 s`, …), and mizuki sent 6
  of those back to the Mac: 3 because its copy, which had answered nothing yet, took itself
  for 10 tokens/s (`start here in about 1100 s … there in 62 s`: fixed since,
  [above](#a-request-that-waits-and-more-copies-of-a-busy-model)), 3 later on figures that were
  right (44 to 49 s there, 35 s on the Mac). Made again with the fix on mizuki: all 40
  answered, in at most 51.9 s; the Mac sent 23 on to mizuki once its copy was loaded (2 s
  after the burst, with 39 waiting), and mizuki sent 1 back (`start here in about 26 s and end
  in 28 s; there in 20 s`).
- **Another copy, unasked.** During the first busy run below, shiro was started again taking
  models on request while mizuki's 6 clients waited on its 4 sessions: mizuki logged `requests
  of b wait here (2 now, for 62 s): another copy on shiro (… est. 413 tok/s …)`, shiro loaded
  it, and the next 206 requests asked of mizuki ran on shiro.
- **Members that go down and come back.** The Mac's member killed (`SIGKILL`): one member
  showed it unreachable after 2 s, all three after 13 s. Started again on its state directory,
  without `--join`: all three showed it up within 8 s; the Mac showed shiro up some 40 s
  after its start, once shiro had opened reverse links to it again. shiro's member stopped
  (`SIGTERM`): all three showed it unreachable within 5 s; started again on another cluster
  port (18742 for 18741), without `--join`: up for all three within 10 s, and mizuki logged
  `member 7a40b658 listens on port 18742 now, not 18741`.
- **A busy GPU's bandwidth.** mizuki's member started with no GPU figure kept and
  `OXINFER_CLUSTER_GPU_BUSY=60,20`, Qwen3.5-0.8B listed with `parallel=4` and loaded by the
  first of 6 client loops of 400-token answers (each loop asking again as soon as it had its
  answer; 517 answers, 206,800 tokens in 424 s, 5 or 6 requests in flight at every look): the
  busy figure, 816.1 GB/s, was published 2 min 26 s after the start (`"busy": true` in
  `speed.json`), raised to 818.7 and 820.8 by later measurements, and replaced by an idle one
  (815.2, `"busy": false`) within 10 s of the clients' end. Idle, the same card measured 816 and
  821. So with 6 requests on 4 sessions the best of five copies under load reaches what the
  card does idle. (A first run was spoilt by the copy above: once shiro ran the requests,
  mizuki's card had nothing to do and measured 821, idle, at the moment the busy figure was
  due.)

Not checked on these machines that morning: the CPU estimates, the L40S (gpujp has no SSH), a
split, the 50 MB/s of a download, the Spark as the slower side of a move (its GPU's lock was
held by other work for most of the morning), a member that dies while it runs a request. The
estimates, the download rates and the Spark's side of a move were taken up again later
(below); the L40S, a split across machines and a member that dies were not.

### The estimates against runs

The CLI of one build (`--profile ci`) on each machine, under each machine's lock for its GPU
work, beside the live servers (which were not touched): one greedy answer of 512 tokens to
one story prompt (`--no-system --max-tokens 512`), twice; the decode rate the CLI prints,
the better of the two. "default" is what the CLI and the server do (the MTP draft on
Qwen3.5-4B / 9B), "plain" is `--no-draft`. The GPU estimates take the bandwidth each member
measured on the morning above (the RTX 5080 816 GB/s, the RTX PRO 6000 1472, the DGX Spark
245, the M3 Ultra 784); the CPU ones the rates `calibrate` gave that day (the Spark's Grace:
bf16 130, q8 137, q4 149, GGUF Q8_0 133, Q4_K 140 GB/s; the Threadripper of mizuki: 75, 80,
96, 80, 89, with other jobs on it, a load average of 17 to 49 over the runs). Qwen3-8B
`Q4_K_M` is not in the catalog: it is estimated as any GGUF of its size (93% of 5 GB read a
token, 34 layers), as a member would. The "before" column is the estimate before this fit
(the MTP draft not counted), "now" the estimate now (`the_estimates_against_runs` holds every
"now" within 12% on a GPU, 20% on a CPU):

| machine | model | tokens/s | before | now |
|---|---|---|---|---|
| mizuki (RTX 5080) | Qwen3.5-0.8B | 369.1 | 312 (-15%) | 359 (-3%) |
| | Qwen3.5-4B plain | 88.4 | 85 (-4%) | 87 (-2%) |
| | Qwen3.5-4B default | 106.7 | 85 (-21%) | 107 (0%) |
| | Llama 3.2 1B Q4_K_M | 695.6 | 456 (-34%) | 632 (-9%) |
| | Qwen3-8B Q4_K_M | 134.1 | 109 (-19%) | 146 (+9%) |
| shiro (RTX PRO 6000) | Qwen3.5-0.8B | 496.4 | 413 (-17%) | 506 (+2%) |
| | Qwen3.5-4B plain | 141.9 | 135 (-5%) | 143 (+1%) |
| | Qwen3.5-4B default | 164.6 | 135 (-18%) | 176 (+7%) |
| | Qwen3.5-9B plain | 83.4 | 81 (-3%) | 83 (0%) |
| | Qwen3.5-9B default | 111.8 | 81 (-27%) | 102 (-9%) |
| | Llama 3.2 1B Q4_K_M | 929.7 | 608 (-35%) | 860 (-8%) |
| | Qwen3-8B Q4_K_M | 220.8 | 166 (-25%) | 227 (+3%) |
| DGX Spark (GB10) | Qwen3.5-0.8B | 131.0 | 136 (+4%) | 142 (+8%) |
| | Qwen3.5-9B plain | 13.9 | 16 (+12%) | 15 (+9%) |
| | Qwen3.5-9B default | 20.0 | 16 (-22%) | 22 (+9%) |
| | Llama 3.2 1B Q4_K_M | 246.2 | 197 (-20%) | 264 (+7%) |
| Mac Studio (M3 Ultra) | Qwen3.5-0.8B | 308.6 | 280 (-9%) | 308 (0%) |
| | Qwen3.5-4B plain | 78.4 | 59 (-25%) | 80 (+2%) |
| | Qwen3.5-4B default | 86.2 | 59 (-31%) | 90 (+5%) |
| | Qwen3.5-9B plain | 45.2 | 32 (-29%) | 45 (0%) |
| | Qwen3.5-9B default | 53.0 | 32 (-39%) | 51 (-4%) |
| | Llama 3.2 1B Q4_K_M | 436.6 | 501 (+15%) | 447 (+2%) |
| | Qwen3-8B Q4_K_M | 105.2 | 102 (-3%) | 103 (-3%) |
| DGX Spark (Grace CPU) | Qwen3.5-0.8B bf16 | 60.8 | 55.5 (-9%) | 63.0 (+4%) |
| | Qwen3.5-0.8B q8 | 110.2 | 71.2 (-35%) | 96.7 (-12%) |
| | Qwen3.5-0.8B q4 | 171.8 | 83.9 (-51%) | 140 (-18%) |
| | Qwen3.5-9B bf16 plain | 7.6 | 8.9 (+17%) | 7.4 (-2%) |
| | Qwen3.5-9B bf16 default | 11.3 | 8.9 (-21%) | 9.6 (-15%) |
| | Qwen3.5-9B q8 plain | 13.5 | 14.1 (+5%) | 13.2 (-2%) |
| | Qwen3.5-9B q4 plain | 24.2 | 20.6 (-15%) | 23.7 (-2%) |
| | Llama 3.2 1B Q4_K_M | 116.0 | 77.4 (-33%) | 110.6 (-5%) |
| | Llama 3.2 1B Q8_0 | 78.9 | 54.9 (-30%) | 72.2 (-9%) |
| mizuki (Threadripper CPU) | Qwen3.5-0.8B bf16 | 37.6 | 39.9 (+6%) | 40.2 (+7%) |
| | Qwen3.5-0.8B q8 | 62.2 | 55.4 (-11%) | 66.0 (+6%) |
| | Qwen3.5-0.8B q4 | 98.6 | 72.1 (-27%) | 110 (+12%) |
| | Qwen3.5-4B bf16 plain | 7.2 | 9.6 (+33%) | 8.1 (+12%) |
| | Qwen3.5-4B bf16 default | 8.9 | 9.6 (+8%) | 10.5 (+18%) |
| | Qwen3.5-9B bf16 plain | 4.2 | 5.3 (+27%) | 4.3 (+4%) |
| | Qwen3.5-9B q8 plain | 7.3 | 8.8 (+21%) | 7.9 (+8%) |
| | Qwen3.5-9B q4 plain | 13.7 | 14.4 (+5%) | 15.9 (+16%) |
| | Llama 3.2 1B Q4_K_M | 73.8 | 58.4 (-21%) | 77.8 (+5%) |
| | Llama 3.2 1B Q8_0 | 44.0 | 37.6 (-15%) | 46.6 (+6%) |

(The Spark's Qwen3.5-0.8B on its GPU was 131 tokens/s in the CLI here and 158 in the server's
`peak_tokens_per_sec` the morning above, a difference not looked into. The "before" GPU
figures of the 0.8B are the ones that morning printed for the members; the others are
computed with the earlier constants. mizuki's CPU figures are low for its memory, which other
jobs shared: the earlier fit's own run of Qwen3.5-9B bf16 there was 5.9 tokens/s, where this
one was 4.2.) What the fit changed is in [Where a model goes](#where-a-model-goes): the MTP
draft's gain, the CPU's layer cost and fits, the CUDA reference's layer cost and GGUF rate,
and the Metal reference, now the M3 Ultra.

### The Spark as the slower side of a move

A model the DGX Spark and shiro both hold, loaded on the Spark, shiro idle with the files:
by the estimates above, with what their members measured, the move rule
([A loaded model moves to a much faster member](#a-request-that-waits-and-more-copies-of-a-busy-model))
gives:

| model, where it decodes | Spark est. (run) | shiro est. (run) | ratio est. (runs) | moves? |
|---|---|---|---|---|
| Qwen3.5-9B bf16, the GPUs | 21.9 (20.0) | 102 (111.8) | 4.7 (5.6) | yes: past the factor of 2, and 72 s saved on one answer of 2,000 tokens for a load of 13 s (19.3 GB at 1.5 GB/s) |
| the same, shiro without the files | 21.9 | 102 | 4.7 | no: 19.3 GB at 20 MB/s (nobody measured) is 16 min, at the 29 MB/s shiro measured 11 min, past the 5 min a move may take |
| the same with `device=cpu` | 9.6 (11.3, plain 7.6) | 11.7 (not run) | 1.2 | no: shiro's CPU (`calibrate`: bf16 159 GB/s) is not twice the Grace's (130) |
| Qwen3.5-0.8B, the GPUs | 142 (131) | 506 (496) | 3.6 (3.8) | yes, when shiro is idle (10 s saved on an answer for a load of about a second) |

So the Spark is a side a model leaves for shiro whenever both decode it on their GPUs, the
estimated ratio being under the runs' (the Spark's GPU estimates are 7% to 9% high, shiro's
up to 9% low), and never the other way round; with both on their CPUs the two are about as
fast and nothing moves. Checked by `the_spark_as_the_slower_side_of_a_move`
(`src/server/cluster/place_tests.rs`, the first three rows and shiro to the Spark, through
`auto::migrate_pick`, the rule `migrate` applies); on the machines: not run (the move was run
from the Mac to shiro, [above](#on-four-machines-of-one-lan)).

## The link

Measured with `tools/cluster/linkbench.rs` (a TCP sender / echo, one thread per stream; the
numbers are the sender's) and perftest, both ends unprivileged, the interfaces as Ubuntu left
them (MTU 1500, adaptive interrupt coalescing):

```sh
rustc -O tools/cluster/linkbench.rs                        # on both machines
./linkbench server 0.0.0.0:47000                           # on 10.100.80.2
./linkbench tput 10.100.80.2:47000 8 5                     # 8 streams for 5 s
./linkbench rr 10.100.80.2:47000 65536 5000                # 64 KB there and back, 5000 times
ib_send_bw -d rocep1s0f1 -x 3 -s 65536 -D 4                # on 10.100.80.2, then with its address
ib_send_lat -d rocep1s0f1 -x 3 -s 4096 -n 20000 10.100.80.2
```

| | port 1 (`enp1s0f1np1`) | port 2 (`enP2p1s0f1np1`) |
|---|---|---|
| TCP, 1 stream | 10.6-17.0 Gb/s | 21.9 Gb/s |
| TCP, 2 / 4 / 8 streams | 22.6-39.0 / 52.9 / 98.9-107.6 Gb/s | 26.8 / 52.6 / 103.0 Gb/s |
| both ports, 4 streams each | 66.9 Gb/s | 54.5 Gb/s |
| request + reply of 4 KB, p50 / p99 | 80-170 us / 0.86-1.15 ms | 153 us / 0.87 ms |
| request + reply of 64 KB, p50 / p99 | 269-295 us / 1.1-1.3 ms | 276 us / 0.81 ms |
| request + reply of 1 MB, p50 / p99 | 0.99-1.09 ms / 2.7-2.9 ms | 0.96 ms / 2.4 ms |
| `ping` | 0.99 ms average | 1.28 ms average |

(Ranges: two runs half an hour apart. Loopback on the same machine, for scale: 120 Gb/s on one
stream, 18 us for 4 KB, 42 us for 64 KB.)

RDMA (RoCE v2, `rocep1s0f1`, GID index 3) works without privileges: `ib_send_bw` and
`ib_write_bw` 13.0 GB/s (104 Gb/s) on one queue pair at 64 KB and 1 MB messages; `ib_send_lat`
1.8 us at 64 bytes, 3.1 us at 4 KB, 9.1 us at 64 KB (99th percentile 12.8 us).

What follows from these numbers:

- A hop per token is nearly free. A decode step of a split 27B model sends one hidden state
  (20 KB) and reads the logits back (248,320 `f32`, 1 MB): a 1 MB round trip is 1 ms at the
  median, and the step itself takes 99 ms on this hardware. Measured: 2.0-2.5 ms more per
  token (below).
- A prompt chunk is cheap too: 2048 tokens of hidden states are 42 MB, 20-30 ms at the
  one-stream rates above, against 1.6-2.8 s of computation for the chunk.
- So plain TCP is enough, and oxinfer uses nothing else. RDMA would cut a hop from 0.2 ms to
  0.01 ms, which is worth having only for a design that crosses the link many times per token
  (routed experts on the other machine, say: tens of round trips per token and megabytes of
  activations; not built).
- The TCP round trips are slow for the link (0.1-0.3 ms where RDMA takes 0.01 ms). Busy
  polling takes the 4 KB one to 22-28 us (below): most of it is the wait for the interrupt
  and the wake-up of the reader, not the wire.

### Tuning the link (needs root)

Each change was applied on both machines, measured, and put back; the machines are as they were.

| | 1 stream | 2 streams | 8 streams | 4 KB p50 / p99 | 64 KB p50 / p99 | 1 MB p50 / p99 |
|---|---|---|---|---|---|---|
| as found (MTU 1500) | 17.0 Gb/s | 39.0 | 107.6 | 80 us / 1.15 ms | 295 us / 1.28 ms | 0.99 / 2.89 ms |
| MTU 9000 | 48.2 | 81.4 | 111.1 | 623 us / 1.31 ms | 276 us / 1.24 ms | 0.66 / 1.47 ms |
| MTU 9000, busy polling 50 us | 44.1 | 94.9 | 111.0 | 28 us / 51 us | 266 us / 0.95 ms | 0.86 / 2.00 ms |
| MTU 9000, busy polling, coalescing off | 55.4 | 93.5 | 110.2 | 22 us / 43 us | 174 us / 1.09 ms | 0.56 / 1.45 ms |
| MTU 1500, busy polling, coalescing off | 13.0 | 45.5 | 104.5 | 395 us / 1.69 ms | 174 us / 0.85 ms | 0.60 / 1.43 ms |

```sh
# on both machines, for both ports (runtime only: gone at the next boot)
sudo ip link set dev enp1s0f1np1 mtu 9000          # was 1500
sudo ip link set dev enP2p1s0f1np1 mtu 9000
ping -M do -s 8972 -c 3 10.100.80.2                # must pass before anything uses the link
sudo sysctl -w net.core.busy_read=50 net.core.busy_poll=50          # were 0
sudo ethtool -C enp1s0f1np1 adaptive-rx off adaptive-tx off rx-usecs 0 tx-usecs 0   # were on, on, 8, 8
```

MTU 9000 triples what one TCP stream carries (17 to 48-55 Gb/s), which is what copying weights
from one machine to the other and a split model's prompt chunks use; busy polling takes a
small request and its reply from 0.1-0.6 ms to 22-28 us. oxinfer was not measured with these
settings. What they could give it, from the figures here: a split model's decode step spends 2
of its 100 ms on the hop, most of it the megabyte of logits coming back, which MTU 9000 with
busy polling moved in 0.56 ms instead of 0.99; a prompt chunk's 20-30 ms of transfer would be
under 10 ms, of 1.6 s; forwarded requests would not change (their cost is the accept, below).
A percent or two: oxinfer needs none of it. To keep the settings: an `mtu: 9000` under each of
the two interfaces in the machine's netplan file, `net.core.busy_read = 50` and
`net.core.busy_poll = 50` in a file under `/etc/sysctl.d/`, and the `ethtool -C` line in a
networkd-dispatcher or systemd unit (ethtool settings have no netplan key). Busy polling spends
CPU time in every socket read of the machine, not only the link's.

## Peers: one endpoint, two machines

Static peers: what there was before the cluster. The peers are named on the command
line, reached on their HTTP port with their API key, and only the server that names them forwards.
A server can have static peers and be a member of a cluster at once: both kinds are machines a
request may go to.

```sh
# machine B (10.100.80.2): an ordinary server, on the link's address only, with a key
oxinfer serve --listen 10.100.80.2:8091 --api-key "$KEY" --model q=/path/to/model.gguf

# machine A: the endpoint clients use
oxinfer serve --listen 127.0.0.1:8080 --api-key "$KEY" \
    --model q=/path/to/model.gguf --peer 10.100.80.2:8091
```

`--peer [http://|https://]HOST:PORT[,key=KEY][,fingerprint=SHA256]` is repeatable (`"peers": ["HOST:PORT,key=KEY", ...]` or
`[{"addr": ..., "key": ..., "fingerprint": ...}]` in a `--config` file; `peer` in `ServerOptions::set`). `KEY` is
the peer's `--api-key`, by default the front's own (or an admin key the peer stores: a
[user key](server.md#api-keys) may not read the peer's state, and the peer is then not used).

**The link is not an open door.** A peer is used only if it refuses requests without its key:
the front checks, and a peer that answers without one is listed as not used, with the reason
(`GET /health`, the status page). A front with a peer and no key for it does not start. Bind
the peer to the link's address (`--listen 10.100.80.2:PORT`), not to `0.0.0.0`: its key then
only travels over the cable. A peer at a loopback or local-network address named without a
scheme is reached over plain HTTP, as before: the key and the conversations cross the link in
the clear, which is fine for a cable between two machines and not for a network others are on.
`--peer https://HOST:PORT` reaches it over TLS on the same port, and `fingerprint=SHA256` (the
one the peer printed at start) pins its self-signed certificate; without it the certificate is
trusted the first time and remembered ([HTTPS](server.md#https), "Clients of another oxinfer").
A peer at any other address is reached over TLS unless it is named `http://`. Checked in the
tests on one machine: a pinned `https://` peer's models are listed by the front, and a peer
pinned to another fingerprint is not used. A request forwarded over `https://`, and the timings
below, were not measured over TLS.

What the front does:

- **`GET /v1/models`** lists its own models and the peers', each with `nodes`: where it is
  listed (`"local"`, the peers' addresses).
- **A model only a peer lists**: the request is forwarded as it came (any `POST` that names a
  `model`, in a JSON body or a form; tried with chat completions, token counts, image
  generation and embeddings, not with the form endpoints), and the response passed through as
  it arrives, server-sent events included. A cancel on the front
  (the status page, `Api::cancel`), or a client that goes away (see below for a response that
  is not streamed), closes
  the connection to the peer and tells it to stop the request (`POST /v1/cluster/cancel` with
  the name the front gave the request: a response that is not streamed is not written until it
  is done, so the peer would not notice the closed connection). The thread that waits for the
  peer's answer is not left to the closed connection to wake it: it looks every 250 ms whether
  its request was ended (a cancel, a client that left, the watch). Linux and macOS wake a read
  on a connection that is shut down, Windows does not: there a cancelled request whose answer
  is not streamed went on waiting, here and on the peer, until the system gave the half-closed
  connection up, two minutes later. That is what the two image tests of `tests/cluster.rs`
  took on the Windows runner, in each of the four runs looked at: 240 s for two such cancels
  and 366 s for three, against 4 s on Linux; one run never ended at all. With the look, a
  listener that takes a request and never answers it, and a cancel that wakes nothing, end
  the request in under a second on Linux (`peer::tests`); on Windows it is compiled, not
  run.

  A client that goes away from a response that is not streamed is seen by the same look:
  nothing is written to such a client until the answer is whole, so its leaving was found
  out only then, and the peer computed the answer to its end for nobody. The thread that
  waits for the peer is the one that serves the client's connection, and every 250 ms it
  peeks at it (one byte, waited for 1 ms, nothing taken): at the end of the connection, or a
  reset, the request ends with status 499 and the peer is told to stop. With a listener that
  never answers as the peer, the request of a client that closed its connection is gone from
  the front and stopped on the peer in under a second, and the request of a client that
  stays waits on (`peer::tests`); without the look that test fails after its 30 s. What is not
  seen: a client that sent something more before it closed (the next request already; over
  TLS, the alert of an orderly close, which a client that is killed or times out does not
  send), a client behind a proxy that keeps its own connection open, and a request that a
  member sent on in its turn (that member is told to stop by the one before it). A client
  that closes only its sending side and still waits for the answer is taken for one that
  left, as it already was for a streamed response.

  The other waits of this kind were looked for in the whole server, and end the same way
  now (a look every 250 ms at a flag set beside the shutdown), each with a test that leaves
  the shutdown out as Windows does (`cluster::tests::wake`, 1.1 s for the three; each fails
  after its 30 s when the flag is not set):

  | The wait | Ended by | Where no read wakes, it lasted |
  |---|---|---|
  | a member's connection between two requests | the server stops, the node leaves its cluster | up to 120 s (its own limit), or until the member closed it (30 s when it is idle) |
  | a reverse link waiting to be taken up | the same | up to 90 s (half the parking time, then the whole of it) |
  | a split's first connection waiting for the member to load its layers | the member is found gone, the split ends or the front leaves | up to 1800 s on every system |
  | a split's front waiting for its member's answer | the member is found gone | up to `OXINFER_SPLIT_TIMEOUT`, 1800 s: the request busy, the model not unloaded, no new split |
  | a split's member waiting for the front's next pass | the front is found gone, the server stops | for ever: the thread and the last layers kept |

  The last two matter when the other machine goes away without a word (power, a cable):
  a process that ends closes its connections, and that wakes a read on every system. What
  already had a limit short enough, or polls a flag, was left alone: the handshakes and
  hellos (8 s), the throughput burst (10 s), the polls of a member (3 s) and the calls to it (5 s), the HTTP
  listener and the split worker's (they look for connections every 25 ms and 20 ms, and at
  whether they stop). The cluster port's listener is ended by a connection the server makes
  to itself, which works on every system; should that connection fail, the listener ends at
  the next connection anyone makes. A split's hello now waits up to `OXINFER_SPLIT_TIMEOUT`
  (1800 s by default) for the member to load its layers. If the member goes away during
  the load, the front stops waiting within 250 ms of learning that, without starting over
  at another address. A write that blocks still has its timeout only (30 s, or 1800 s
  by default on a split).

  On Windows, Winsock documents a connection as indeterminate after a receive times
  out. Where a wait can expire and the connection stay open, the server waits for
  readability with `WSAPoll` before it calls `recv`. This includes the HTTP listener's
  idle and streaming reads, the peek for a client that left, static peers and member links.
  A poll that times out takes no data. If a receive itself times out after the poll,
  the connection ends. TLS checks readiness only when it needs more bytes from TCP,
  so a reader can still take the rest of a buffered record immediately.

  The peer's errors come back as
  the peer worded them. The connection to the peer is kept for 2 s after a response and reused
  by the next request: a new one waits for the peer's listener to accept it, which looks for
  connections every 25 ms.
- **A model both list** goes to the machine that holds the conversation, else to the least
  loaded one: a machine where the model is loaded and has a free session (`--parallel`; one
  request at a time for the other kinds) first, then one where it is not loaded, then one where
  the request would wait; fewer requests in flight first; the front first when equal. The
  front counts its own requests as it sends them and reads each peer's other requests every
  2 s: the peer says which of its requests each server sent it, so one that has ended on the
  front and that the peer still lists (a cancel reaches it at its next step) is not taken for
  somebody else's. (A peer of 0.0.28 or older does not say: after such a request it can look
  busy until its next answer.) `OXINFER_PEER_DEBUG=1` prints each choice.
- **Conversations stay where their cache is**: a chat request goes back to the machine its
  conversation last ran on, while that machine has a free session and no request of the same
  conversation is still running. A conversation is told by the `X-Session-Id` header when the
  client sends one (opencode does), else by how it starts (the system prompt and the first
  message, which every later request repeats). The front remembers the last 8192.
- **Models on request** (`auto_models`): a model no machine lists goes to the front when it
  fits in its free memory, else to the peer with the most free memory it fits in, else to a
  machine that would have to unload idle models. The size is the model's files on the front's
  disk; a model the front does not have is tried on the front first, and passed on when the
  front cannot take it (no memory, no disk, cannot fetch it).
- **Profiles** (`MODEL@PROFILE`, [learning.md](learning.md)): always the same machine, the
  first (the front, then the peers in order) that has the profile, else the first that lists
  the model. The learn directory is each machine's own: episodes are logged where the request
  ran, and `/v1/episodes`, `/v1/outcomes` and `/v1/profiles` are not forwarded, so outcomes are
  reported to, and adapters trained on, the machine that holds the profile.
- **A peer that is down** costs one warning line and no waiting: connections are given 2 s to
  open and a poll 3 s to be answered, the peer is asked again every 2 s and used again once it
  answers. Requests it was running end with an error (`502`, `peer_unavailable`; an error event
  on a stream) when nothing listens there any more, or after 30 s without an answer to the
  polls. A request for a model that is also on another machine runs there instead when the
  peer could not be reached at all.
- **Status**: `peers` in `GET /api/web/activity` (the status page's data) has each peer's
  state, the reason it is not used, its models, its free memory and the requests forwarded to
  it, and a running request has the `peer` it is on; the status page shows both (its Peers
  table was written for this, not looked at in a browser). `GET /v1/cluster` is what each
  server tells its fronts (its models with their requests in flight, its free memory, its own
  peers), and `GET /health` names the peers that are not used.

The tests of `tests/cluster.rs` run two servers of one process on loopback ports, with tiny
checkpoints on the CPU: the list of models, a chat model only the peer has (complete and
streamed replies, an error, a token count), a conversation that stays on its machine and one
that goes back to the peer it started on, two requests arriving together, a cancel on the
front and a client that leaves (streamed and not), a peer that is not there at start, comes,
and goes away again (with and without the model on the front), peers without a key or with
another one, two servers naming each other, a model on request with and without the memory
for it on each side, and a profile on the peer. Not covered by a test: the 30 s without an
answer after which a silent peer's requests are ended, and a model on request that the front
cannot fetch.

### Measured

`unsloth/Qwen3.8-27B-GGUF`'s `UD-Q4_K_M` (16.6 GB) loaded on both Sparks with `parallel=8`,
`N` chat requests at once, each its own conversation, 200 tokens each
(`tools/cluster/chat_bench.py tput URL KEY q N 200 LABEL`, run on the front's machine; tokens
generated by all of them over the time from the first request to the last reply):

| requests at once | one Spark (asked directly) | both, through the front | of them on the peer | |
|---|---|---|---|---|
| 1 | 10.9 tok/s | 10.3 tok/s | 0 | |
| 2 | 12.9 | 21.1 | 1 | 1.64x |
| 4 | 14.5 | 25.0 | 2 | 1.72x |
| 8 | 15.4 | 28.1 | 4 | 1.82x |
| 16 | 15.4 | 30.3 | 8 | 1.97x |

(One run each. The single request ran on the front's own machine, the other Spark: 10.3
against 10.9 tok/s is the two machines, not the front. At 16, half of the requests wait on one
machine and none on two.) Requests that repeat an earlier conversation's beginning go back to
its machine, as meant: a benchmark that sends the same prompts again measures that, not the
balancing (the first run of this table did, and put 2 of 2 and 3 of 4 on one machine).

The time to the first streamed token of a model only the peer has (Llama-3.2-1B `Q4_K_M`, a
one-line prompt, 40 requests one after the other, three rounds, from the front's machine;
`chat_bench.py ttft`):

| | median | mean | 90th percentile |
|---|---|---|---|
| the peer asked directly, over the link | 7.0-7.3 ms | 9.7-12.6 ms | 27-28 ms |
| through the front | 10.8-13.4 ms | 16.1-17.5 ms | 30-31 ms |
| directly, 3 s between requests (15 requests) | 17.4 ms | 16.3 ms | 29 ms |
| through the front, 3 s between requests | 33.8 ms | 30.3 ms | 41 ms |

So a forwarded request costs 4-6 ms at the median when the front has a connection to the peer
from the last 2 s, and about 15 ms when it has to open one: most of both figures, and of the
direct ones, is the listener, which accepts new connections every 25 ms (before the
connections were kept, every forwarded request paid it twice: 31 ms at the median against 7).

Limits:

- Static peers keep video jobs (`/v1/videos`), management, prompt caches and status local.
  Cluster members support [routed video jobs](server.md#video-generation).
- Two servers may name each other as peers (a forwarded request is never forwarded again), but
  each then balances on its own.
- A peer whose every HTTP worker (`--workers`, default 32) is busy with a response that is not
  streamed has none left to answer the polls, and would look down for that long (by
  construction; not tried).
- The peer's prompt cache and sessions are the peer's: a conversation that moves to the other
  machine (its machine was full, or down) reads its prompt again there.

## A split model by hand: one model, two machines

```sh
# machine B: the last layers, on the link's address
oxinfer split-worker /path/to/model.gguf --listen 10.100.80.2:8092 --key "$KEY"

# machine A: the first layers, and everything else (tokenizer, sampling, the API)
oxinfer serve --model big=/path/to/model.gguf,split=10.100.80.2:8092,split_key="$KEY"
```

Both machines hold the same model files (the worker checks the hidden size, the vocabulary, the
number of layers, the files' size and the size of a row). The worker runs layers `K..L`, the
final norm and the LM head; the front asks it for `K` and loads the embeddings and layers
`0..K`. `K` is `--from K`, else half the layers, and for GLM-5.3 and GLM-5.3-Flash, whose
layers differ in size (three dense ones, then mixture-of-experts), the cut that leaves the
larger side as small as the layers allow, by the bytes of each layer's tensors with the
embeddings counted on the front and the LM head on the worker. GLM-5.4 is cut before or after
its looped region, never inside it, each looped layer's bytes counted once per cycle (the
work of a token: [GLM-5.4](glm.md#glm-54)). `oxinfer split-worker MODEL
--plan` prints the cut and what each side holds, and stops. The weights are mapped, so each side
reads its own layers only. Each side keeps the caches of its layers. `split_key` defaults to
`$OXINFER_SPLIT_KEY`, as the worker's `--key` does; a worker does not start without one. As for
peers: plain TCP, the key and the hidden states in the clear, for a cable and nothing wider.

Each pass, the front runs its layers and sends the residual stream after layer `K - 1` as raw
`f32` rows; the worker answers with the logits, or the final hidden states, that the caller
asked for. `f32`, not `f16`: nothing is rounded on the way, and with each pass goes what the front's
thread chose its kernels by ([below](#the-kernels-of-a-pass)), so the two halves compute what
one machine does where that was checked (see the checks below), and the payload is too small
to matter (above).
A row is what the layers pass each other for one token: the hidden state, or the four
hyper-connection copies of it that are GLM-5.3-Flash's residual stream (16,384 floats, 64 KB a
token). Nothing else of the first layers is needed by the rest, with one exception that
GLM-5.3-Flash's published layers do not have: a GLM-5.3 attention layer without an indexer of
its own reuses the choice of the last one before it, and when that one is on the other side of
the cut the choice (the positions each query of the pass attends to) follows the rows. The
position a pass starts at is in its header; the KDA states, the latent caches and the indexer's
pools are each layer's own and stay on its side.

- **Decoding** takes the two halves in turn: one stream is no faster than on one machine. Its
  worth is the memory: a model up to about twice one machine's.
- **Prompts are pipelined**: a prompt chunk nothing reads the hidden states of is not waited
  for, so the front starts chunk `n + 1` while the worker runs chunk `n`.
- **Concurrent requests** (`--parallel`): a decode step of several sessions sends each
  session's row as soon as the front has it, and the worker runs it while the front is on the
  next session.

Why a cut between layers and not something finer (estimates from the link's figures above, for
a model of 40 layers and hidden size 5120; none of this was built): keeping a
mixture-of-experts model's routed experts on the other machine crosses the link once per layer
instead of once per pass. Per decoded token that is 40 round trips of a hidden state, 8-12 ms
on TCP as found (1 ms with busy polling or over RDMA); per prompt chunk of 2048 tokens, 40
times 42 MB each way, 3.4 GB, which is 1.5-3 s on one TCP stream at MTU 1500 (0.3 s over RDMA
or eight streams). The memory it frees is the same as a cut between layers, which crosses
once, so the cut between layers is the one to extend to those models.

Not supported with `split` (refused at load, or off): MTP and DSpark drafts, prompt lookup, LoRA
adapters and profiles' adapters, interventions, weight streaming, the prompt cache and session
snapshots, the Qwen path's mixture-of-experts layers, Qwen4-Exp, LFM3, MiniMax's lightning
attention, Granite 3.
Images were not tried. If the worker stops, the requests in flight fail (the engine panics on
their threads with the worker's error; behind the server that is a 502, `split_unavailable`)
and the model has to be loaded again once the worker is back: its half of every session is
gone. Without a cluster `split` is asked for; a split of the automatic kind, when a model does
not fit, is the cluster's ([above](#a-model-too-large-for-one-member)).

### The kernels of a pass

Which kernel a matmul of quantized weights takes on the CPU is not the model's and the pass's
matter alone. The thread that runs it says three things: whether it is reading a prompt (then
the default prefill GEMM rounds the activations to int8 where the CPU has that kernel,
aarch64 and x86-64 with AVX-512 VNNI, and is the exact one elsewhere), which prefill GEMM is
selected (`prefill_gemm`), and up to how many tokens a pass runs on the decode kernels (7; an
engine with drafts or prompt lookup raises it for its process). The worker's thread is another
thread of another process, so the front sends its three answers with every pass and every
request for logits, and the worker runs its half under them whatever its own process has set.

Before that (the `OXSPLIT2` link) a Qwen-path worker took a prompt's chunk for a pass outside
a prompt: its layers ran chunks of more than 7 tokens (the decode kernels' limit) on the exact
GEMM while one machine runs them on the int8 one. That is the difference the cluster showed on Llama-3.2-1B
`Q4_K_M` ([above](#on-two-sparks)). Found on one x86-64 machine with AVX-512 VNNI (CPU, 32
threads, worker and front on loopback), where the whole model's rows of logits were the same
from one run to the next and the split model's were not the whole model's after any prompt of
16 tokens or more (equal after 1 and 2): the residual stream left the front's layer 7 with the
whole model's bits and the worker's first layer, 8, with others. The same text and
log-probabilities up to 0.29 apart behind `oxinfer serve`. GLM-5.3's worker did take a
prompt's chunk for one; the limit of the decode kernels and a `prefill_gemm` given to the
front alone reached no worker. The tests had not shown it: their checkpoints were not
quantized, and the 27B comparison ran on the GPUs (by the code, a prompt chunk on CUDA's
prefill plan goes through none of these kernels).

A worker and a front of the two sides of that change refuse each other at the hello. What is
still each process's own, and so has to be given to both sides alike: `quant` and `device` (a
cluster passes these two on), `cpu_q8k`, `cpu_repack`, `gpu_exact` and their environment
variables. And two machines with different CPUs have different kernels to choose from: a
split between such machines was not tried.

### What was checked

The split model gives the bits of the whole one:

- On the CPU, in the tests of `src/split.rs` (a worker and a front in one process, over
  loopback), with tiny random Qwen3.5 (Gated DeltaNet layers on both sides, and attention on
  the worker alone), Qwen3 and Llama checkpoints: the logits after a prompt read in chunks,
  after decode steps, after a checkpoint and a cut back to it, from a copied session, from a
  batched step of two sessions, and the tokens of a three-request conversation through the
  engine with its cache reuse. Those checkpoints are `bf16`; all but the conversation (prompt
  chunks of 16 tokens) also with the tiny Llama quantized at load (`q8`, `q4`), which is what
  fails without [the kernels of a pass](#the-kernels-of-a-pass) on a CPU with the int8
  GEMM. And with a worker that only notes them: the front's three answers are what the
  worker's thread has, pass after pass, in its pool's jobs too.
- On the CPU with `bartowski/Llama-3.2-1B-Instruct-GGUF`'s `Q4_K_M` (16 layers, 8 a side, a
  `split-worker` and the front on loopback), on one x86-64 machine (AVX-512 VNNI) and on one
  Spark: `split_bench`'s 129 rows of logits after a prompt of 3000 tokens (three chunks), 64
  greedy steps and 64 steps of 4 sessions, identical with `cmp`; `split_chat`'s two turns
  (the second from the cache of the first), identical files. On the x86-64 machine also
  prompts of 1, 2, 16, 31, 32, 33, 64 and 300 tokens with 8 steps each (the same hash of the
  rows), a prompt of 1575 tokens with a worker of 3 threads and a front of 32, then 32 and 6
  (the files of the whole model with 32 threads, which are also those it writes with 5 and
  with 1), and behind `oxinfer serve` three requests at temperature 0 (46, 165 and 1250
  prompt tokens, the second continuing the first) with the log-probabilities of the whole
  model's server, where the whole model decodes as a server's does and the split one plainly.
  The build before the fix, for comparison: on the x86-64 machine other rows than the whole
  model's from the first one on (prompts of 16 to 300 tokens) and other log-probabilities
  behind the server; on the Spark other `split_chat` files (a first reply of 99 tokens against
  the whole model's 93).
- The same in the tests of `src/glm5.rs`, with tiny random GLM-5.3-Flash (KDA and MLA layers,
  hyper-connections, pools, a sparse indexer) and GLM-5.3 checkpoints cut before every layer:
  before a layer with an indexer, before one that reuses the choice made on the other side
  (which then crosses), before a KDA layer. The logits after a prompt read in chunks, after
  greedy steps, after a checkpoint and a cut back to it, the final hidden states of a pass,
  two copies of a session, and a three-request conversation through the engine (a tokenizer
  with the chat format's tokens), which goes back to its checkpoints on both sides.
- On the two Sparks (CUDA on both), with `unsloth/Qwen3.8-27B-GGUF`'s `UD-Q4_K_M` (16.6 GB, 64
  layers, 32 on each machine): the logits after the prompt, after each of 64 greedy steps and
  after each of 64 steps of 4 sessions at once, 129 rows of 248,320, written to a file by the
  whole model on one machine and by the split one, and compared with `cmp`: identical, for a
  prompt of 8192 tokens and for one of 16384.

```sh
# on 10.100.80.2
oxinfer split-worker Qwen3.8-27B-UD-Q4_K_M.gguf --listen 10.100.80.2:8092 --key "$KEY"
# on 10.100.80.1
cargo run --release --example split_bench -- Qwen3.8-27B-UD-Q4_K_M.gguf --prompt 16384 --dump whole.f32
cargo run --release --example split_bench -- Qwen3.8-27B-UD-Q4_K_M.gguf --prompt 16384 --dump split.f32 \
    --split 10.100.80.2:8092 --key "$KEY"
cmp whole.f32 split.f32
```

| Qwen3.8-27B `UD-Q4_K_M`, CUDA | one Spark | split over two | |
|---|---|---|---|
| prompt of 8192 tokens (4 chunks of 2048) | 802 tok/s | 1178-1188 tok/s | 1.48x |
| prompt of 16384 tokens (8 chunks) | 738 tok/s | 1250-1256 tok/s | 1.70x |
| decoding, one stream | 98.7 / 107.1 ms per token | 100.7 / 109.6 ms | +2.0 / +2.5 ms |
| decoding, 4 sessions at once | 14.6 tok/s together | 16.6-16.7 tok/s | 1.14x |

(The two decode figures: after the 8192-token prompt and after the 16384-token one. The split
runs were made twice each; the whole-model runs once.) As estimated from the link: the prompt
gets `2n / (n + 1)` of one machine's speed with `n` chunks in the pipeline (1.6 and 1.78 here)
less the transfers, and a decode step pays one hop, 20 KB out and the 248,320 logits (1 MB)
back, which is the 1 MB round trip measured above twice over. Sending the logits as `f16`, or
sampling on the worker, would take most of those 2 ms back; neither is done. The whole model's
4 sessions run as one batched step on one GPU, the split model's as 4 steps that overlap across
the two machines.

Behind the server (`--model big=...,split=10.100.80.2:8092,split_key=...,parallel=8`, the same
model and worker), a question at temperature 0 got the same reply from the split model as from
the whole one on the front's machine, and `N` chat requests at once of 200 tokens each gave
10.6 tok/s for 1, 13.7 for 2, 15.9 for 4 and 17.8 for 8 together; the whole model on the same
server with the same plain decoding (`draft=none,lookup=0`) 10.6 for 1 and 14.0 for 4 (one run
each).

On the Qwen path a model larger than one machine was not run: the nearest one it loads is
Llama-3.3-70B at `f16` (`bartowski/Llama-3.3-70B-Instruct-GGUF`, four files, 141 GB), which was
not downloaded. After the handshake took the size of a row (what GLM-5.3-Flash needed), the 27B
comparison was run once more (a 4096-token prompt, 32 greedy steps, 32 steps of 4 sessions, 65
rows of logits): identical, 818 tok/s for the prompt on one Spark and 1038 split.

### GLM-5.3-Flash at 4 bits

`ggml-org/GLM-5.3-Flash-GGUF`'s `Q4_K` is 181.4 GB (a 9 MB file with the metadata, and one with
the tensors): half as much again as a Spark's memory. One Spark can only stream it from disk
([streaming](streaming.md#streaming-weights-from-flash-models-larger-than-ram)); two hold it.

```sh
# on 10.100.80.2: layers 24..45, the final norm and the LM head
oxinfer split-worker GLM-5.3-Flash-Q4_K-00001-of-00002.gguf --listen 10.100.80.2:8092 \
    --key "$KEY" --device cpu
# on 10.100.80.1: the embeddings, layers 0..24 and the conversation
cargo run --release --example split_chat -- GLM-5.3-Flash-Q4_K-00001-of-00002.gguf --wait \
    --save split device=cpu split=10.100.80.2:8092 split_key="$KEY"
# one Spark alone, streaming (`split_chat` without `split`), and the two replies compared
cargo run --release --example split_chat -- GLM-5.3-Flash-Q4_K-00001-of-00002.gguf \
    --save whole device=cpu
cmp split.turn1 whole.turn1
```

`split_chat` is the engine with `key=value` options; a server's model takes the same ones. Its
system prompt is a fixed text (no date in it), so that the files of two days can be compared. To
serve the split model (the worker as above, then on the front's machine, with
`OXINFER_SPLIT_KEY` set to the worker's key):

```sh
oxinfer web --listen 0.0.0.0:8080 \
    --model glm=GLM-5.3-Flash-Q4_K-00001-of-00002.gguf,device=cpu,split=10.100.80.2:8092
```

Both machines need both files of the GGUF (each maps the whole file and reads its own half).
Of the served model one chat completion was checked (a correct short answer); streaming,
tools and a long conversation through the server were not.

- **The cut** is by bytes (`split-worker --plan`, from the file's tensor table): layer 24 of
  45, 91.2 GB on the front (the embeddings and 24 layers, three of them dense) and 90.2 GB on
  the worker (21 layers and the LM head). Half the layers (`--from 22`) would be 82.6 and
  98.7 GB; `--from 23` 86.9 and 94.5.
- **Each side reads its half into memory behind the load**, four threads in file order, and
  says when it has (`[split: layers 0..24 read, ...]`; `Engine::split_ready`; `split_chat
  --wait`). Without it a pass meets the disk at every routed expert it uses for the first time
  (8 of 288 per token and layer, 14 MB each). `OXINFER_SPLIT_WARM=0` leaves the reading to the
  passes. The other half of the file is mapped and never read.
- **Each pass** sends 64 KB a token (the four copies) and, for a decode step, reads the
  154,880 logits back (620 KB): by the link's figures above, about a millisecond a token.
- **A conversation goes back to its checkpoints on both sides**: the worker takes one when the
  front does (81 MB of KDA states and convolution histories on the front and 72 MB on the
  worker with this cut: 18 and 16 KDA layers) and goes back when a pass names an earlier
  position.
- **`device=cpu` on both sides** is what to ask for. The GLM-5.3 code has no CUDA path of its
  own: with a device its matrices go through the general offload, which takes passes of 32
  tokens or more (prompt chunks; a decode step runs on the CPU either way) and copies each
  matrix it uses into device memory, which on a Spark is the same memory the mapped file's
  pages are in.

**The real weights**, on the two Sparks with the commands above (`device=cpu`, 20 threads a
side; the file's SHA-256 checked on both), three conversations split and the same three on
one Spark streaming:

| | two Sparks, split | one Spark, streaming |
|---|---|---|
| prompt, 76 tokens | 3.4 s (22 tok/s) | 49.7 s (1.5 tok/s) |
| prompt, 341 tokens (the built-in tools) | 10.2 s (33 tok/s) | 87.1 s (3.9 tok/s) |
| decoding, over the five replies | 7.05 to 7.21 tok/s | 1.32 to 2.24 tok/s |
| second turn's first token (175 of 189 prompt tokens from the checkpoint) | 1.06 s | 10.7 s |
| process memory | 84.9 GB front, 84.5 GB worker | 86.0 GB |

- All five replies are the same split and whole: the `--save` files are identical (`cmp`), and
  they hold each reply token with the bits of its log-probability and of the five most likely
  tokens' (100, 38, 113, 23 and 99 lines). Whole rows of logits were not compared on the real
  weights.
- Those files are replies to that day's prompt: `split_chat` then took the engine's default
  system prompt, which says the local date, so the same commands on another day give other
  files (as [the cluster's runs](#on-two-sparks) found the next day, before the reason was
  known). `split_chat` now takes a fixed system prompt without a date and prints it;
  `--system TEXT` gives another. With `--system` set to the default prompt of that evening
  (`... The current local date is 2026-11-29 Sunday (UTC+09:00, JST).`, and its sentence
  about tools with `--tools`), the build with [the kernels of a
  pass](#the-kernels-of-a-pass) wrote the same five files the day after, split (one run;
  the whole model streaming was not run again).
- The replies are coherent: the sky's blue in three sentences as asked, with a thinking block
  when asked for one; the calculator called with `1234.5 * 6789 - 2^20` and its result
  (7332444.5) read back in the answer.
- Each side read its half behind the load in 50 s (front, 90.3 GB) and 63 s (worker, 90.0 GB),
  but the file had just been read for its checksum and was in part in the page cache: the
  time from a cold disk was not measured. Each machine showed 117 GB available with its half
  resident (mapped file pages).
- The streaming run came second, on the front's machine, with that half of the file still in
  its page cache: its figures are not a cold start's either.

Before the weights were there, the same commands ran on the real file's metadata and tensor
table with a hole in place of the data (every weight a zero):

- With `device=cuda` on both sides the 76-token prompt took 10.2 s the first time against
  1.7 s on the CPU (the first copies of the matrices; 3.4 GB more in use on the worker), and
  decoding stayed at 7.2 tokens/s. A long prompt on the device was not tried, and none of
  this with the real weights.
- The processes showed 84 to 85 GB resident each while `mincore` counted all of the 90 (as
  with the real weights): the gap was not explained.

Not measured: a long prompt, a cold load.
