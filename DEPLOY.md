# Deploying FolioVerdict for Free

This repository ships a shared, multi-architecture (`amd64` + `arm64`) non-root [Dockerfile](./Dockerfile), a strict [.dockerignore](./.dockerignore), and a [compose.yaml](./compose.yaml) for **Hugging Face Spaces** and **Oracle Cloud Always Free**.

> Both `Dockerfile` and `compose.yaml` keep Streamlit's default `enableCORS=true` and `enableXsrfProtection=true` enabled. Only disable them via Hugging Face Space Variables (Option A below) where the platform's iframe proxy requires it for file uploads.

---

## 0. Test Locally with Docker (Optional)

```bash
docker build -t folioverdict:local .
docker run --rm -p 7860:7860 folioverdict:local
```

Open `http://localhost:7860`. To verify the health endpoint:

```bash
curl http://localhost:7860/_stcore/health
# Expected: ok
```

Or test the Oracle Cloud Compose setup locally:

```bash
docker compose up --build
# Open http://localhost:8501
```

---

## Option A — Hugging Face Spaces (Easiest, Free, Sleeps When Idle)

Specs: **2 vCPU, 16 GB RAM** (`CPU basic`, free tier). Public by default; sleeps after inactivity.

### Step 1: Create a Docker Space
1. Sign in at [huggingface.co/spaces](https://huggingface.co/spaces) and click **Create new Space**.
2. Choose a Space name (e.g., `folioverdict`).
3. Select **Docker** as the Space SDK → choose **Blank** template.
4. Hardware: **CPU basic · 2 vCPU · 16 GB · Free**.
5. Visibility: **Public**.

### Step 2: Configure Space Variables (Required for File Uploads)
In your Space go to **Settings → Variables and secrets → New variable** and add both:

| Name | Value | Why |
| :--- | :--- | :--- |
| `STREAMLIT_SERVER_ENABLE_XSRF_PROTECTION` | `false` | Prevents `AxiosError 403` when uploading Zerodha/Groww Excel/CSV files in the **Portfolio** and **Risk** workspaces inside HF's iframe proxy. |
| `STREAMLIT_SERVER_ENABLE_CORS` | `false` | Matches HF's cross-origin iframe proxy for WebSockets and uploads. |

> Never upload `.streamlit/secrets.toml` or API keys to a public Space repo. Add any secrets under **Settings → Variables and secrets → New secret**.

### Step 3: Add Hugging Face Frontmatter to the Space's `README.md`
Clone your new Space repo (or edit in the HF web UI) and place this YAML block at the **very top** of `README.md` in the Space repo:

```yaml
---
title: FolioVerdict
emoji: 📈
colorFrom: gray
colorTo: yellow
sdk: docker
app_port: 7860
pinned: false
---
```

> Keep this frontmatter in the Hugging Face Space repository's `README.md` (you do not need to add it to your GitHub `README.md`).

### Step 4: Copy Runtime Files & Push to Hugging Face
Copy the repo files into the Space checkout (or add the HF remote and push only the runtime files — never `.env`, `.venv`, or `.streamlit/secrets.toml`):

```bash
git clone https://huggingface.co/spaces/<your-hf-username>/<your-space-name> hf-space
cp Dockerfile .dockerignore requirements.txt *.py hf-space/
mkdir -p hf-space/.streamlit
cp .streamlit/config.toml hf-space/.streamlit/config.toml
# Prepend the YAML frontmatter from Step 3 to hf-space/README.md

cd hf-space
git add .
git commit -m "Deploy FolioVerdict Docker Space"
git push
```

Hugging Face will automatically build the container and serve the app at `https://huggingface.co/spaces/<your-hf-username>/<your-space-name>` on port `7860`. Check the **Logs** tab if the build or startup fails.

---

## Option B — Oracle Cloud Always Free (24/7, Custom Domain, HTTPS)

Specs: **Ampere A1 ARM** (up to 4 OCPUs / 24 GB RAM total Always Free; even 2 OCPUs / 12 GB RAM handles FolioVerdict comfortably) or AMD `VM.Standard.E2.1.Micro` (1 GB RAM — tight for heavy scans; prefer Ampere A1). Requires card verification for account creation; free instances never sleep.

### Step 1: Provision the VM
1. In the Oracle Cloud Console: **Compute → Instances → Create instance**.
2. Image: **Ubuntu 24.04 Minimal** (or **22.04 LTS**).
3. Shape: **Ampere → `VM.Standard.A1.Flex`** — set **2 OCPUs, 12 GB RAM** (or up to 4 / 24 GB if available in your home region).
4. Networking: Assign a **public IPv4 address**.
5. Add your SSH public key and create the instance.

> If your region reports *Out of host capacity* for Ampere A1, retry at a different time or choose a different availability domain.

### Step 2: Open HTTP/HTTPS Ports in OCI Console
In your instance's **Subnet → Default Security List → Add Ingress Rules**:
- Source CIDR: `0.0.0.0/0`, IP Protocol: `TCP`, Destination Port Range: `80`
- Source CIDR: `0.0.0.0/0`, IP Protocol: `TCP`, Destination Port Range: `443`

*(Do **not** open port `8501` publicly — Caddy will proxy HTTPS traffic to `127.0.0.1:8501`.)*

### Step 3: Connect & Install Docker + Firewall Rules
SSH into the VM:

```bash
ssh ubuntu@<your-vm-public-ip>
```

Install Docker Engine + Compose plugin (works on both `arm64` and `amd64`):

```bash
sudo apt-get update && sudo apt-get upgrade -y
curl -fsSL https://get.docker.com | sudo sh
sudo usermod -aG docker "$USER"
newgrp docker
docker --version && docker compose version
```

Oracle Ubuntu images include `iptables` rules that drop ports `80`/`443` by default. Allow them and persist across reboots:

```bash
sudo iptables -I INPUT 6 -m state --state NEW -p tcp --dport 80 -j ACCEPT
sudo iptables -I INPUT 6 -m state --state NEW -p tcp --dport 443 -j ACCEPT
sudo apt-get install -y iptables-persistent
sudo netfilter-persistent save
```

*(If you also enable `ufw`, allow `OpenSSH`, `80/tcp`, and `443/tcp` before enabling it.)*

### Step 4: Deploy FolioVerdict with Docker Compose
```bash
git clone <your-repo-url> folioverdict
cd folioverdict
docker compose up -d --build
```

Verify the container is healthy and responding locally:

```bash
docker compose ps
curl http://127.0.0.1:8501/_stcore/health
# Expected: ok
```

### Step 5: Add Automatic HTTPS + WebSocket Proxy with Caddy
Point your domain's DNS `A` record (e.g., `app.yourdomain.com`) to `<your-vm-public-ip>`, then install Caddy:

```bash
sudo apt-get install -y debian-keyring debian-archive-keyring apt-transport-https curl
curl -1sLf 'https://dl.cloudsmith.io/public/caddy/stable/gpg.key' | sudo gpg --dearmor -o /usr/share/keyrings/caddy-stable-archive-keyring.gpg
curl -1sLf 'https://dl.cloudsmith.io/public/caddy/stable/debian.deb.txt' | sudo tee /etc/apt/sources.list.d/caddy-stable.list
sudo apt-get update
sudo apt-get install -y caddy
```

Replace `/etc/caddy/Caddyfile` with (substituting your domain):

```caddyfile
app.yourdomain.com {
    encode gzip
    reverse_proxy 127.0.0.1:8501
}
```

Caddy automatically obtains and renews a Let's Encrypt TLS certificate and proxies Streamlit WebSockets with zero extra headers. Reload Caddy:

```bash
sudo systemctl reload caddy
sudo systemctl status caddy --no-pager
```

Open `https://app.yourdomain.com`.

*(No custom domain yet? For temporary testing only, you can change `compose.yaml` ports to `"8501:8501"`, open TCP `8501` in OCI + `iptables`, and visit `http://<your-vm-public-ip>:8501` — avoid uploading real broker statements over plain HTTP.)*

### Step 6: Updating & Logs
```bash
cd ~/folioverdict
git pull
docker compose up -d --build

# Check logs
docker compose logs -f --tail=100
```

> **Note on PDF timestamps:** The `python:3.13-slim` container defaults to UTC. If you want `pdf_generator.py` timestamps in IST, install `tzdata` in the image and set `TZ=Asia/Kolkata` in `compose.yaml`.

---

## Before Going Public / Monetizing
- **Data feeds:** `stock_engine.py` and `metals_engine.py` rely on `yfinance`, which may be rate-limited/blocked on cloud IPs and is **not licensed for commercial redistribution**. Switch to official NSE/BSE files or a licensed market-data API before monetizing.
- **Compliance & privacy:** Add a clear *"Educational tool — not SEBI-registered investment advice"* disclaimer and state clearly that uploaded broker files are processed strictly in-memory for the session and never persisted on disk.
- **Secrets:** Never commit `.streamlit/secrets.toml` or `.env`; `.dockerignore` excludes them from the image build context.
