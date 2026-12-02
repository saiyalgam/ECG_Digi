# Run and deploy the ECG Digitizer Tester web app

The web app (`app.py`, Streamlit) lets testers:
- upload ECG images or PDFs, plus optional originals matched by file name;
- choose the layout;
- see the trace drawn on the image (Dice), the original vs digitized plot (SNR) and per-lead numbers;
- download the results.

## 1. Test the front end locally (VS Code or any PC)
1. Install once, as in README.md section 2, plus Streamlit:
   ```bash
   pip install -r requirements.txt -r requirements-app.txt
   ```
2. Start the app:
   ```bash
   streamlit run app.py
   ```
3. Open **http://localhost:8501**:
   - In VS Code Remote-SSH: **Ports → Forward a Port → 8501**, then open http://localhost:8501.
   - Optional password: set `ECG_APP_PASSWORD` before starting. Windows: `set ECG_APP_PASSWORD=mysecret`; Linux/macOS: `export ECG_APP_PASSWORD=mysecret`.
4. Test with `samples/batch_example`: upload `00057_hr.png` + `00057_hr.hea` + `00057_hr.dat` → expect Dice about 0.99 and SNR about 15–17 dB.

## 2. Push to GitHub
Git LFS is needed. The weights are 90 MB and 23 MB; `.gitattributes` already routes `*.pt`, `*.pdf`, `*.png`, `*.jpeg` and `*.dat` to LFS.

1. Create an **empty private** repository on github.com, e.g. `ecg-digitizer-app`. Don't add a README.
2. In this folder, run:
   ```bash
   git lfs install
   ```
   ```bash
   git add .
   ```
   ```bash
   git commit -m "ECG digitizer tester app"
   ```
   ```bash
   git branch -M main
   ```
   ```bash
   git remote add origin https://github.com/<your-org>/ecg-digitizer-app.git
   ```
   ```bash
   git push -u origin main
   ```
3. Check on GitHub that the `.pt` files show "Stored with Git LFS".

## 3. Deploy: choose where the model runs
The model needs PyTorch, 110 MB of weights and **about 6 GB RAM per ECG**.

| Platform | Works? | Notes |
|---|---|---|
| **Hugging Face Spaces (Docker)** | ✅ free CPU tier: 2 vCPU, 16 GB RAM | about 2–4 min per ECG; public by default (make it **private**); third-party hosting |
| **Our AWS EC2 (Mumbai)** | ✅ T4 GPU, about 25 s per ECG | patient data stays in our AWS account (see section 3c) |
| Streamlit Community Cloud | ❌ | about 1–3 GB RAM: the model is killed |
| Vercel | ❌ for the model | serverless Python is capped at about 250 MB bundle, 1–3 GB RAM and short timeouts, with no GPU. It can host only a static front end that calls a backend (EC2/HF) through an API. |

### 3a. Hugging Face Spaces (recommended cloud option, free Gradio SDK)
The Space uses **`app_gradio.py`**. Docker Spaces are paid, so we use the free Gradio SDK; the README header already says `sdk: gradio`. Create the Space with **SDK: Gradio → Blank**, hardware **CPU basic (free)**. The login user name is `tester`, and the password is the `ECG_APP_PASSWORD` secret. The steps below are otherwise unchanged; ignore the Docker wording.


1. On huggingface.co, go to **New → Space**:
   - SDK: **Docker** (blank template);
   - hardware: **CPU basic (free)**;
   - visibility: **Private**.
2. Under **Settings → Variables and secrets**, add a secret `ECG_APP_PASSWORD`.
3. Push this repo to the Space. It's a git remote like GitHub, using an HF access token as the password:
   ```bash
   git remote add space https://huggingface.co/spaces/<user>/ecg-digitizer-tester
   ```
   ```bash
   git push space main
   ```
   Or link the GitHub repo with a GitHub Action.
4. The Space builds the `Dockerfile` (about 10 min the first time) and serves the app at `https://huggingface.co/spaces/<user>/ecg-digitizer-tester`. That's your tester link.
5. **Use public or approved data only on a third-party host.** Tricog, ReMeDi, Cardea and Mindray patient files must not be uploaded there.

### 3b. Vercel (front end only, optional)
Vercel can host a web page, but the digitizer must run elsewhere (EC2 or HF) behind an HTTP API. That API is the deferred REST-API ticket and needs management approval. Until then, use 3a or 3c.

### 3c. AWS EC2 (GPU, patient-data-safe)
1. On the server, run `ADDR=0.0.0.0 tester_kit/start_app.sh`.
2. In the AWS security group, open port 8501 to the testers' IPs only.
3. Link: `http://<server-ip>:8501` (no HTTPS). See the step-by-step guide in the project notes.
