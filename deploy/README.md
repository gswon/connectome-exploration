# Running and deploying the website

The site (`site/`) is a **static website**. The 165,122-neuron brain and the MuJoCo fly body run in
each visitor's browser. The server only hands out files (about 150 MB), so a small VM with no GPU
is enough.

Two browser rules decide how it must be served:

1. **Cross-origin isolation.** The simulator shares the brain's memory between threads
   (`SharedArrayBuffer`). The server should send `Cross-Origin-Opener-Policy: same-origin` and
   `Cross-Origin-Embedder-Policy: require-corp`. If it doesn't, `coi-serviceworker.js` adds them,
   at the cost of one extra page reload on the first visit.
2. **HTTPS or localhost only.** Browsers enable shared memory and service workers only on secure
   pages. `http://<vm-ip>` will **not** work. Use a domain with HTTPS, or a tunnel (see below).

Use desktop Chrome or Edge. Firefox works without WebGPU, which makes it slower; Safari is untested.

## 1. Run it on your laptop

You need Node 22+ and npm (and Python only to regenerate data):

```sh
cd Newer-approach/site
npm ci                       # once
npm run dev                  # http://localhost:5173  (live reload while editing)
```

To check exactly what will be deployed:

```sh
npm run build                # -> site/dist (about 150 MB)
npx vite preview --port 4173 # http://localhost:4173, sends the isolation headers
node scripts/nulls_smoke.mjs http://localhost:4173/            # quick checks (about 30 s)
node scripts/nulls_smoke.mjs http://localhost:4173/ --arena    # also runs the fly (1-3 min)
```

The smoke test needs Playwright's browser once: `npx playwright install chromium`.

## 2. Regenerate the data shown on the pages (optional)

Run these from `Newer-approach/`. The Python environment is created as described in the top-level
README.

```sh
.venv/bin/python scripts/04_export_browser_nulls.py --sweeps 1 4 16 64   # page 1 + 2 shuffled brains
cd site
node scripts/nulls_record_actions.mjs 4 native,strength,histogram     # page 3 runs (merged into actions.json)
node scripts/nulls_record_actions.mjs 4 native@8,native@9             # page 3 normal-vs-normal baseline
npm run build
```

The shuffled brain currently on the site was made before the improved sampler: it used only 4- and
6-cycle moves, 64 sweeps, and started from native. Re-export it with longer chains before sharing
results widely. Every re-export replaces `site/public/data/nulls/*`, and the servers below never
cache those files.

## 3. Put it on the VM

The recommended route is Caddy, because it fetches and renews the HTTPS certificate on its own.

1. **VM basics (Ubuntu or Debian):**
   ```sh
   sudo apt update && sudo apt install -y caddy rsync
   sudo mkdir -p /srv/flybrain && sudo chown "$USER" /srv/flybrain
   ```
2. **Network:** open ports **80 and 443**, both in the VM firewall (`sudo ufw allow 80,443/tcp`)
   and in the cloud or security-group rules. Then point a DNS **A record** (for example
   `flybrain.yourlab.org`) at the VM's public IP.
3. **Upload the site** from your laptop:
   ```sh
   cd Newer-approach
   deploy/publish.sh you@vm-host:/srv/flybrain/
   ```
   The script builds the site, checks that every page and data file is present (and that the
   unpacked tables are not), then copies it with `rsync`. To upload an existing build without
   rebuilding, add `--no-build`. To preview what would be copied, add `--dry-run`.
4. **Configure Caddy:** in `deploy/Caddyfile`, replace `flybrain.example.org` with your domain.
   Then:
   ```sh
   scp deploy/Caddyfile you@vm-host:/tmp/Caddyfile
   ssh you@vm-host 'sudo mv /tmp/Caddyfile /etc/caddy/Caddyfile && sudo systemctl reload caddy'
   ```
   Within a minute Caddy has a certificate and the site is live at `https://<your-domain>/`.
5. **Verify** from your laptop:
   `cd site && node scripts/nulls_smoke.mjs https://<your-domain>/ --arena`

If the VM already runs nginx, use `deploy/nginx.conf` instead (TLS via `certbot --nginx`).

### No domain name?

Serve on the VM's localhost only (block 2 in `deploy/Caddyfile`, port 8080), then pick one:

| Option | How | Who can open it |
|---|---|---|
| SSH tunnel | `ssh -L 8080:localhost:8080 you@vm-host`, then open http://localhost:8080 | Anyone you give SSH access to |
| Tailscale | install Tailscale on the VM, `sudo tailscale serve --bg 8080` | Devices in your tailnet (HTTPS name provided) |
| Cloudflare Tunnel | `cloudflared tunnel --url http://localhost:8080` | Anyone with the generated `https://…trycloudflare.com` link |

All three count as secure pages, so the simulator works.

### Keeping it private

The results are unpublished, so you may want only invited people to see it.

- In Caddy, uncomment the `basic_auth` block. Create the password hash with `caddy hash-password`.
- In nginx, use the `auth_basic` lines.
- Alternatively, rely on the tailnet or SSH tunnel options above.

## 4. Updating

Change code or data locally, run `npm run build`, run the smoke test against the preview, then run
`deploy/publish.sh you@vm-host:/srv/flybrain/` again. Caddy and nginx serve the new files
immediately; no restart is needed.

## 5. Troubleshooting

| Symptom | Cause and fix |
|---|---|
| Arena never loads; console shows `SharedArrayBuffer is not defined` or `crossOriginIsolated false` | The page is not secure (plain `http://` on an IP) or the headers are missing. Use HTTPS or a tunnel, and check the headers with `curl -sI https://<domain>/ \| grep -i cross-origin`. |
| Page reloads once on first visit | The service-worker fallback is active, meaning the server is not sending the headers. This is harmless, but the Caddy and nginx configs above avoid it. |
| 404 for `data/...` | The upload is incomplete. Rerun `publish.sh` (it refuses to upload an incomplete build). |
| Shuffled brain looks old after re-export | A browser cache from an older server config. Hard-reload; `/data/nulls/` is served with `Cache-Control: no-cache`. |
| Very slow fly | Each visitor's computer runs the brain. Tick “Faster mode” (vision off), close other tabs, use Chrome or Edge. |

## Sizes and traffic

- The deployed folder is about 150 MB.
- A first visit downloads roughly 30-60 MB per page: the neuron table, the graph, and 21 MB of
  shuffled weights on pages that use them. Later visits are mostly served from the browser cache.
- Credit the sources on any public deployment:
  - the simulator, 3D fly and arena: [Lulzx/fly-brain](https://github.com/Lulzx/fly-brain) (MIT);
  - the connectome: MaleCNS v1.0 (Janelia FlyEM / Cambridge / Google; Berg et al. 2026);
  - the body model: flybody.

  Check the MaleCNS data licence at male-cns.janelia.org before making the site public.
