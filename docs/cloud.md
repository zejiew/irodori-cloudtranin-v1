# Training and generation on a cloud GPU

中文版：[cloud.zh.md](cloud.zh.md)

The desktop normally trains LoRA adapters and synthesizes speech on the machine it runs on.
A **cloud backend** moves that work to another computer with a GPU: the desktop keeps the
recordings, the interface and the history, and only the compute travels.

Two situations this is for:

* a computer without a usable NVIDIA card (or without enough video memory for the size of
  base you want to train on) can still be *where the work is decided*;
* a training run too heavy for the desktop's card can run on a rented machine, and the
  resulting voice comes back as the same kind of local checkpoint.

## What "cloud" means here

There is no vendor and no account. The backend is **a program in this repository**, run by
you on whatever machine has the GPU — a lab server, a rented instance, a gaming PC on the
same network:

```bash
python -m irodori_tts.cloud.server --host 0.0.0.0 --port 7863 --token <secret>
```

It runs the same pinned upstream code (`train.py`, the inference runtime, the codecs) the
desktop bundles, so a checkpoint trained there loads here and a voice made here speaks
there. The protocol is small and documented in `irodori_tts/cloud/protocol.py`; nothing in
it is specific to a particular host, so a different transport (a shared folder, an SSH
tunnel, a queue) can be put in front without touching the application.

## Setting it up

1. On the GPU machine, get this program and its dependencies, including the server extra:

   ```bash
   pip install -e ".[cloud]"
   ```

   Training and generation also need what the desktop needs: torch (CUDA), the upstream
   sources, and the base model. The server finds a base in this order:
   * `--base-map "v4.1-small=/data/Irodori-TTS-v4.1-Small"` (a local folder or a
     `model.safetensors` file),
   * `--resources <data-folder>/resources` (a desktop data folder's installed bases),
   * Hugging Face — the catalog repository, downloaded on first use into
     `~/.cache/irodori-cloud`.

2. Start it with a token. Listening on anything but loopback **requires** a token; the
   server refuses to start without one, because an open port would be an open GPU:

   ```bash
   python -m irodori_tts.cloud.server \
       --host 0.0.0.0 --port 7863 \
       --root /data/irodori-cloud-jobs \
       --token "$(python -c 'import secrets; print(secrets.token_urlsafe(24))')" \
       --base-map "v4.1-small=/data/Irodori-TTS-v4.1-Small"
   ```

3. In the desktop, **Settings → Cloud backend**: switch it on, enter the address
   (`http://192.168.1.10:7863`) and the token, and press **Test connection**. The answer
   names the device and the PyTorch version, which is what the status strip shows while a
   cloud task runs.

Both sides must speak the same protocol version (they are the same build of this program);
a mismatch is reported instead of half-working.

## What happens to a job

```
desktop                                        cloud server
  preprocess (local, needs the codec)            |
  POST /api/v1/jobs  ── manifest + latents ──►   job folder, one thread, stop file
        ▲                                        train.py (upstream, unchanged)
        │  GET /jobs/{id}/events?since=N  ◄────  progress / loss / stage lines
        │  GET /jobs/{id}                    ◄──  state, step, artifacts
        └─ GET /jobs/{id}/files/adapter.zip ◄──  LoRA adapter, zipped
  unpack into runs/<run>/checkpoints/checkpoint_cloud
```

* Preprocessing always happens on the desktop: the recordings, the codec and the encoded
  latents are local. Only the latents (a few tens of megabytes) are uploaded.
* Training runs the real `train.py` as a subprocess of the server, with
  `--stop-file`, so **Save and stop** works exactly as it does locally: the trainer saves a
  complete checkpoint at a safe boundary and the desktop downloads it.
* The job's events are mirrored into the task's own log, so the loss curve, the progress
  bar and the remaining-time estimate work unchanged.
* **Train more** and **Resume** continue the *same* cloud job: the trainer's recovery state
  (optimizer, RNG, dataloader position) stays on the server and never crosses the wire.
* A finished cloud run is an ordinary run of the project: it is listed with its steps, has
  samples, exports, and can be used for generation like any other.

Generation works the same way: the reference audio (and, if the voice is a trained one,
the adapter as a zip) is uploaded, the server synthesizes, and the wav plus its record come
back into `generations/<id>/`. Batch generation uploads its reference audio once and brings
back one wav per item.

## Reliability

The parts that matter when a network is involved:

* **Every job submission carries a request id** (`X-Irodori-Request`). The server remembers
  it: a client that retries after a dropped answer gets the job it already started rather
  than a second training run. Uploads are retried with the same id.
* **The job folder is the state.** `job.json` holds the state, counters and artifacts;
  `events.jsonl` holds the numbered log. A restarted server keeps its jobs and marks a job
  that was mid-flight as failed with a sentence, instead of pretending it is still running.
* **A lost server does not hang the window.** After five consecutive failed polls the task
  ends with "the cloud server stopped answering", and the run keeps whatever checkpoint the
  server published (reported by the next poll once it is reachable).
* **Stopping is honoured at a safe boundary**, never mid-write: the trainer's own stop file
  is used, and the desktop waits for the job's final state instead of killing a connection.
* **Artifacts are checked before use**: a zip that would unpack outside the job folder is
  refused, a download that ends early is retried rather than half-written, and the adapter
  is only registered once its `complete.json` marker and weights are both there.

## Costs and limits

* One job at a time per GPU by default (`Service.concurrency`); further jobs queue.
* Job folders are pruned to the most recent `--keep` (default 40).
* A token is one secret for the whole server; there are no per-user accounts, so treat it
  like a password and put the server behind a VPN, an SSH tunnel, or TLS-terminating proxy
  when it is not on a trusted network. The client speaks HTTPS without extra flags.
* The desktop's **local API** (`Settings → Local API`) is a different thing: it serves
  generation requests to other programs on this machine, and does not use the cloud.

## Self-test without a GPU

The wire protocol and the desktop-side worker can be exercised without a GPU, a base model
or torch:

```bash
python -m irodori_tts.cloud.selftest       # protocol: upload, idempotence, events, download, cancel
python -m irodori_tts.cloud.e2e_check      # desktop side: settings -> payload -> run -> task -> checkpoint
python -m irodori_tts.cloud.check_messages # every message key the code uses exists in both languages
```

The self-test starts a real server on a real socket with the GPU work stubbed out, and checks
the uploads, request-id idempotence, event ordering, artifact download, the worker's unpacking
and checkpoint record, cancellation and the error paths.

## Files

| Path | What it is |
| --- | --- |
| `irodori_tts/cloud/protocol.py` | Wire format and failures both sides agree on |
| `irodori_tts/cloud/client.py` | The desktop's transport: jobs, events, artifacts |
| `irodori_tts/cloud/worker.py` | The desktop-side compute task (upload, wait, download) |
| `irodori_tts/cloud/server.py` | The HTTP service: job registry, queue, FastAPI routes |
| `irodori_tts/cloud/runners.py` | What a job runs: the trainer, the inference runtime |
| `irodori_tts/cloud/selftest.py` | The protocol self-test |
| `irodori_tts/cloud/e2e_check.py` | The desktop-side end-to-end check |
| `irodori_tts/cloud/check_messages.py` | The interface message keys exist in both catalogs |
| `irodori_tts/cloud/add_messages.py` | Writes new messages into both catalogs |
| `irodori_tts/desktop/cloud_link.py` | The window's view: settings, payloads, job markers |

## Routes

| Method | Path | What it does |
| --- | --- | --- |
| GET | `/api/v1/health` | Version, job kinds, device and readiness (no token needed) |
| POST | `/api/v1/jobs` | Submit a job: multipart with `kind`, `request` (JSON) and files |
| GET | `/api/v1/jobs` | This token's recent jobs |
| GET | `/api/v1/jobs/{id}` | State, counters, message, artifacts |
| GET | `/api/v1/jobs/{id}/events?since=N` | Progress and log lines after sequence N |
| POST | `/api/v1/jobs/{id}/cancel` | Ask for a stop at a safe boundary |
| POST | `/api/v1/jobs/{id}/continue` | Train a finished run on, with a bigger step budget |
| GET | `/api/v1/jobs/{id}/files/{name}` | Download one finished artifact |
