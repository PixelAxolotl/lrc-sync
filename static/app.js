let lrcResult = "";
let lastJobId = "";
let lastSyncFilename = "";
let externalSyncJson = "";
let externalSyncFilename = "";
// What the app itself put in the upload form, so a new song can replace it
// while anything the user typed is kept.
let autoFilledLrc = null;
let autoFilledDuration = null;
let lastLrclibSearchResults = [];
let lastPublishedLrclibId = "";
let lrcredSearchNext = null;
let lrcredSearchQuery = "";

const progressFill = document.getElementById("progressFill");

// Browsers restore checkboxes on reload; keep what depends on them in step.
document.addEventListener("DOMContentLoaded", () => {
    updateFastMode();
    updateCharacterLevelHint();
});

function showProgress(percent, message) {
    const wrap = document.getElementById("progressWrap");
    const label = document.getElementById("progressLabel");
    if (wrap.style.display !== "block") wrap.style.display = "block";
    const targetPercent = Math.min(100, Math.max(0, percent));
    const scale = `scaleX(${targetPercent / 100})`;
    if (progressFill.style.transform !== scale) progressFill.style.transform = scale;
    const pct = Math.round(targetPercent);
    const text = /\d+%/.test(message) ? message : `${message} (${pct}%)`;
    if (label.textContent !== text) label.textContent = text;
}

function hideProgress() {
    document.getElementById("progressWrap").style.display = "none";
    progressFill.style.transform = "scaleX(0)";
}

function showTab(name) {
    const panels = {
        main: 'tabMainPanel',
        paxsenix: 'tabPaxsenixPanel',
        lrcred: 'tabLrcRedPanel',
        openlyrics: 'tabOpenLyricsPanel',
        lrclib: 'tabLrclibPanel',
        check: 'tabCheckPanel',
    };
    for (const [key, panelId] of Object.entries(panels)) {
        document.getElementById(panelId).style.display = name === key ? '' : 'none';
    }
    document.getElementById('tabMain').classList.toggle('active', name === 'main');
    document.getElementById('tabPaxsenix').classList.toggle('active', name === 'paxsenix');
    document.getElementById('tabLrcRed').classList.toggle('active', name === 'lrcred');
    document.getElementById('tabOpenLyrics').classList.toggle('active', name === 'openlyrics');
    document.getElementById('tabLrclib').classList.toggle('active', name === 'lrclib');
    document.getElementById('tabCheck').classList.toggle('active', name === 'check');
    if (name === 'lrclib') {
        // Hand a freshly generated LRC over, but never clobber typed or loaded text.
        const box = document.getElementById('lrclibLrc');
        const untouched = box && (!box.value.trim() || box.value === autoFilledLrc);
        if (untouched && lrcResult && box.value !== lrcResult) {
            const replaced = box.value.trim() !== '';
            box.value = lrcResult;
            autoFilledLrc = box.value;
            updateLrcIssues();
            document.getElementById('lrclibRetryBtn').style.display = 'none';
            document.getElementById('lrclibStatus').textContent = replaced
                ? 'Loaded the new lyrics. Check that the song name, artist and duration match.' : '';
        }
        syncLrclibFields('search');
    }
    if (name === 'check') syncLrclibFields('lrclib');
}

function updateEnWarning() {
    const model = document.getElementById("model")?.value || "";
    const warn = document.getElementById("enWarning");
    if (!warn) return;
    warn.style.display = model.endsWith(".en") ? "block" : "none";
}

// Shown on the "Auto-detect" option only. The selected value never changes, so
// a language found for one song is not forced on the next.
function showDetectedLanguage(code) {
    const options = Array.from(document.getElementById("language").options);
    const auto = options.find((o) => o.value === "");
    const match = options.find((o) => o.value && o.value === code);
    auto.text = code ? `Auto-detect (${match ? match.text : code} detected)` : "Auto-detect";
}

function updateFastMode() {
    const fast = document.getElementById("fastMode").checked;
    // Greedy decode ignores these, so grey them out instead of pretending
    // they still apply.
    for (const id of ["beamSize", "bestOf"]) document.getElementById(id).disabled = fast;
}

function updateCharacterLevelHint() {
    const on = document.getElementById("characterLevel").checked;
    document.getElementById("characterLevelRow").style.display = on ? "none" : "block";
    document.getElementById("characterLevelHint").textContent = on ? "" :
        "Line-level only: returns the .lrc and its timestamps. No words.json or output_sync.json.";
}

// One empty time slot beside each line that will get a timestamp.
function updateGutter() {
    const box = document.getElementById("lyrics");
    const gutter = document.getElementById("gutter");
    if (!box || !gutter) return;
    gutter.textContent = box.value
        ? box.value.split("\n").map((l) => (l.trim() ? "––:––.––" : "")).join("\n")
        : "––:––.––";
    gutter.style.transform = `translateY(${-box.scrollTop}px)`;
}

const lyricsBox = document.getElementById("lyrics");
if (lyricsBox) {
    lyricsBox.addEventListener("input", () => {
        showDetectedLanguage(null);
        updateGutter();
    });
    lyricsBox.addEventListener("scroll", updateGutter);
    // The browser may restore typed lyrics after a reload.
    window.addEventListener("pageshow", updateGutter);
}

// Show the LRC with its timestamps set apart from the words.
function renderResult(text) {
    const box = document.getElementById("result");
    box.textContent = "";
    text.split("\n").forEach((line, i) => {
        if (i) box.append("\n");
        const m = line.match(/^(\[\d{1,3}:\d{2}(?:[.:]\d{1,3})?\])(.*)$/);
        if (!m) return box.append(line);
        const stamp = document.createElement("span");
        stamp.className = "stamp";
        stamp.textContent = m[1];
        box.append(stamp, m[2]);
    });
}

// Search and Upload panels share the same song fields — keep each pair in sync.
const lrclibPairs = [["lrclibTrack", "searchTrack"], ["lrclibArtist", "searchArtist"], ["lrclibDuration", "searchDuration"], ["lrclibAlbum", "searchAlbum"]];
function syncLrclibFields(from) {
    const fromSearch = from === "search" || (from && from.startsWith("search"));
    for (const [a, b] of lrclibPairs) {
        const elA = document.getElementById(a);
        const elB = document.getElementById(b);
        if (!elA || !elB) continue;
        const src = fromSearch ? elB : elA;
        const dst = fromSearch ? elA : elB;
        if (from) dst.value = src.value;
        else if (!dst.value) dst.value = src.value;
        else if (!src.value) src.value = dst.value;
    }
    const hintA = document.getElementById("lrclibDurationHint");
    const hintB = document.getElementById("searchDurationHint");
    if (hintA && hintB) (fromSearch ? hintA : hintB).textContent = (fromSearch ? hintB : hintA).textContent;
}
for (const [a, b] of lrclibPairs) {
    for (const [id, other] of [[a, b], [b, a]]) {
        const el = document.getElementById(id);
        if (el) el.addEventListener("input", () => syncLrclibFields(id));
    }
}

// LRC files in the wild are often Shift-JIS, which FileReader's UTF-8 default
// turns into mojibake, so try each encoding strictly and keep the first that
// decodes cleanly.
function decodeLyrics(buffer) {
    for (const encoding of ["utf-8", "shift_jis", "windows-1252"]) {
        try {
            return new TextDecoder(encoding, { fatal: true }).decode(buffer);
        } catch (e) {
            // wrong encoding, try the next one
        }
    }
    return new TextDecoder().decode(buffer);
}

// [mm:ss] with an optional one- to three-digit fraction; mirrors lrclib.py.
const TIME_TAG_RE = /\[(\d{1,3}):(\d{2})(?:[.:](\d{1,3}))?\]/;

function validateLrc(text) {
    const duplicates = [], out_of_order = [];
    let prev = null, maxSoFar = null;
    text.split("\n").forEach((line, idx) => {
        const m = line.match(TIME_TAG_RE);
        if (!m) return;
        const t = (+m[1]) * 60 + (+m[2]) + Number(`0.${m[3] || 0}`);
        if (prev !== null && t === prev) duplicates.push(idx + 1);
        else if (maxSoFar !== null && t < maxSoFar) out_of_order.push(idx + 1);
        prev = t;
        maxSoFar = maxSoFar === null ? t : Math.max(maxSoFar, t);
    });
    return { duplicates, out_of_order };
}

function lrcIssuesText(v, text) {
    if (!v.duplicates?.length && !v.out_of_order?.length) return "";
    const lines = text != null ? String(text).split("\n") : null;
    const fmt = (nums) => {
        const arr = nums || [];
        const shown = arr.slice(0, 3).map((n) => {
            if (!lines) return `line ${n}`;
            return `line ${n}: "${((lines[n - 1] || "").trim().slice(0, 60))}"`;
        });
        return shown.join(", ") + (arr.length > 3 ? ` (+${arr.length - 3} more)` : "");
    };
    const parts = [];
    if ((v.duplicates || []).length) parts.push(`duplicates ${fmt(v.duplicates)}`);
    if ((v.out_of_order || []).length) parts.push(`out of order ${fmt(v.out_of_order)}`);
    return parts.join("; ");
}

function setPublishEnabled(ok) {
    const btn = document.getElementById("lrclibPublishBtn");
    if (btn) btn.disabled = !ok;
}

let validationFrame = null;
function updateLrcIssues() {
    if (validationFrame !== null) {
        cancelAnimationFrame(validationFrame);
        validationFrame = null;
    }
    const box = document.getElementById("lrclibLrc");
    const v = box ? box.value : "";
    const issues = lrcIssuesText(validateLrc(v), v);
    const el = document.getElementById("lrclibIssues");
    if (el) el.textContent = issues;
    setPublishEnabled(!issues);
    return issues;
}

const lrclibFileBox = document.getElementById("lrclibFile");
if (lrclibFileBox) {
    lrclibFileBox.addEventListener("change", () => {
        const file = lrclibFileBox.files[0];
        const box = document.getElementById("lrclibLrc");
        const status = document.getElementById("lrclibStatus");
        if (!file || !box) return;
        const reader = new FileReader();
        reader.onload = () => {
            box.value = decodeLyrics(reader.result);
            updateLrcIssues();
            if (status) {
                const lines = box.value.split("\n").filter((l) => l.trim()).length;
                status.textContent = `Loaded ${file.name} — ${lines} non-empty line${lines === 1 ? "" : "s"}.`;
            }
        };
        reader.onerror = () => {
            if (status) status.textContent = `Could not read ${file.name}.`;
        };
        reader.readAsArrayBuffer(file);
    });
}

const lrclibLrcBox = document.getElementById("lrclibLrc");
if (lrclibLrcBox) lrclibLrcBox.addEventListener("input", () => {
    if (validationFrame === null) validationFrame = requestAnimationFrame(updateLrcIssues);
});

const downloadModelsBtn = document.getElementById("downloadModelsBtn");
if (downloadModelsBtn) {
    downloadModelsBtn.addEventListener("click", async () => {
        const st = document.getElementById("downloadModelsStatus");
        downloadModelsBtn.disabled = true;
        try {
            const r = await fetch("/api/models/download-all", {
                method: "POST",
                body: new URLSearchParams({ method: document.getElementById("method").value }),
            });
            if (!r.ok) {
                const d = await r.json().catch(() => ({}));
                throw new Error(d.error || "Failed to start download");
            }
            if (st) st.textContent = "Starting model downloads...";
            while (true) {
                await new Promise((r2) => setTimeout(r2, 1000));
                const s = await fetch("/api/models/download-status");
                const d = await s.json();
                if (st) {
                    if (d.running) {
                        st.textContent = `Downloading '${d.current || "..."}'... (${(d.downloaded || []).length}/${d.total} done)`;
                    } else if (d.done) {
                        const errs = Object.keys(d.errors || {});
                        st.textContent = `Done. Downloaded ${(d.downloaded || []).length}/${d.total} models.` + (errs.length ? ` Errors: ${errs.join(", ")}` : "");
                        break;
                    }
                }
                if (!d.running && d.done) break;
            }
        } catch (e) {
            if (st) st.textContent = `Error: ${e.message}`;
        } finally {
            downloadModelsBtn.disabled = false;
        }
    });
}

let runningJobId = "";

async function cancelJob() {
    if (!runningJobId) return;
    document.getElementById("cancelBtn").style.display = "none";
    try {
        // The polling loop sees the cancelled state and resets the page.
        await fetch(`/api/jobs/${runningJobId}/cancel`, { method: "POST" });
    } catch (e) {
        document.getElementById("cancelBtn").style.display = "block";
    }
}

// The server keeps working when one status request fails, so try again for a
// while before giving up. Only a 404 means the job is really gone.
async function pollJob(jobId) {
    for (let attempt = 1; ; attempt++) {
        let gone = false;
        try {
            const response = await fetch(`/api/jobs/${jobId}`);
            if (response.ok) return await response.json();
            gone = response.status === 404;
        } catch (e) {
            // the connection dropped
        }
        if (gone) throw new Error("The server no longer has this job. Was it restarted?");
        if (attempt >= 8) throw new Error("Lost contact with the server.");
        await new Promise((r) => setTimeout(r, Math.min(4000, 250 * 2 ** attempt)));
    }
}

async function align() {
    const audioInput = document.getElementById("audio");
    const youtubeUrl = document.getElementById("youtubeUrl").value.trim();
    const lyrics = document.getElementById("lyrics").value;
    const model = document.getElementById("model").value;
    const method = document.getElementById("method")?.value || "stable-ts";
    const language = document.getElementById("language").value || null;
    const offset = parseFloat(document.getElementById("offset").value) || 0;
    const temperature = parseFloat(document.getElementById("temperature").value) || 0;
    const beamSize = parseInt(document.getElementById("beamSize").value, 10) || 5;
    const bestOf = parseInt(document.getElementById("bestOf").value, 10) || 5;
    const characterLevel = document.getElementById("characterLevel")?.checked !== false;

    const status = document.getElementById("status");
    const error = document.getElementById("error");
    const resultCard = document.getElementById("resultCard");
    const btn = document.getElementById("alignBtn");

    // Validation
    const hasAudio = audioInput.files.length > 0;
    const hasYoutube = youtubeUrl.length > 0;
    if (!hasAudio && !hasYoutube) {
        error.textContent = "Please select an audio file or enter a YouTube URL.";
        return;
    }
    if (!lyrics.trim()) {
        error.textContent = "Please enter lyrics.";
        return;
    }

    // UI state
    error.textContent = "";
    btn.disabled = true;
    resultCard.style.display = "none";
    showDetectedLanguage(null);
    showProgress(0, "Starting...");
    const wordsBtnAtStart = document.getElementById("wordsBtn");
    const syncBtnAtStart = document.getElementById("syncBtn");
    if (wordsBtnAtStart) wordsBtnAtStart.style.display = characterLevel ? "" : "none";
    if (syncBtnAtStart) syncBtnAtStart.style.display = characterLevel ? "" : "none";

    // Build form data (one endpoint handles both file and YouTube)
    const formData = new FormData();
    if (hasYoutube) {
        formData.append("url", youtubeUrl);
    } else {
        formData.append("audio", audioInput.files[0]);
    }
    formData.append("lyrics", lyrics);
    formData.append("model", model);
    formData.append("method", method);
    if (language) formData.append("language", language);
    formData.append("offset", offset);
    formData.append("temperature", temperature);
    // Only when moved: each method has its own defaults, and forcing 5 on
    // stable-ts makes it slower than the setup that was benchmarked.
    for (const [id, name, value] of [["beamSize", "beam_size", beamSize], ["bestOf", "best_of", bestOf]]) {
        const slider = document.getElementById(id);
        if (slider.value !== slider.defaultValue) formData.append(name, value);
    }
    formData.append("separate_vocals", document.getElementById("separateVocals").checked);
    formData.append("character_level", characterLevel ? "true" : "false");
    if (document.getElementById("fastMode")?.checked) formData.append("fast", "true");
    if (document.getElementById("accurateMode")?.checked) formData.append("accurate", "true");
    // Matching knobs: server defaults are the tuned values, so only send
    // overrides when the user has actually changed them.
    const simEl = document.getElementById("similarity");
    if (simEl && simEl.value) formData.append("similarity", simEl.value);
    const thrEl = document.getElementById("acceptThreshold");
    const DEFAULT_ACCEPT_THRESHOLD = 0.4;
    if (thrEl && thrEl.value &&
        Math.abs(parseFloat(thrEl.value) - DEFAULT_ACCEPT_THRESHOLD) > 1e-9) {
        formData.append("accept_threshold", thrEl.value);
    }

    try {
        // Start job
        let response = await fetch("/api/jobs", {
            method: "POST",
            body: formData,
        });
        if (!response.ok) {
            const errData = await response.json().catch(() => ({}));
            throw new Error(errData.error || `Server error: ${response.status}`);
        }
        const { job_id } = await response.json();
        lastJobId = job_id;
        runningJobId = job_id;
        // Reset per-run state so a previous song's name can't leak into this one.
        lastSyncFilename = "";
        const cancelBtn = document.getElementById("cancelBtn");
        if (cancelBtn) cancelBtn.style.display = "block";

        // Poll until done. 500 ms feels live and halves the request count
        // versus the old 250 ms loop.
        while (true) {
            await new Promise((r) => setTimeout(r, 500));
            const job = await pollJob(job_id);

            if (job.stage === "error" || job.error) {
                throw new Error(job.error || job.message);
            }
            // Track the real download name as soon as the server knows it, so
            // the sync button label updates even if polling ends early.
            if (job.sync_filename) lastSyncFilename = job.sync_filename;
            if (job.stage === "cancelled") {
                status.textContent = "Cancelled.";
                error.textContent = "";
                hideProgress();
                btn.disabled = false;
                const cancelBtn = document.getElementById("cancelBtn");
                if (cancelBtn) cancelBtn.style.display = "none";
                return;
            }
            if (job.detected_language && !language) showDetectedLanguage(job.detected_language);
            showProgress(job.percent || 0, job.message || job.stage);

            const wordsBtn = document.getElementById("wordsBtn");
            const syncBtn = document.getElementById("syncBtn");
            if (wordsBtn) wordsBtn.style.display = job.character_level ? "" : "none";
            if (syncBtn) {
                syncBtn.style.display = job.character_level ? "" : "none";
                syncBtn.onclick = downloadSync;
            }

            if (job.done) {
                const cancelBtn = document.getElementById("cancelBtn");
                if (cancelBtn) cancelBtn.style.display = "none";
                lrcResult = job.lrc || "";
                externalSyncJson = "";
                externalSyncFilename = "";
                setResultCredit("");
                renderResult(lrcResult);
                resultCard.style.display = "block";
                resultCard.scrollIntoView({ behavior: "smooth", block: "nearest" });
                status.textContent = "Done!";
                const syncBtn = document.getElementById("syncBtn");
                if (syncBtn) syncBtn.onclick = downloadSync;
                if (job.warnings && job.warnings.length) {
                    status.textContent += " (" + job.warnings.join("; ") + ")";
                }
                hideProgress();
                btn.disabled = false;
                if (job.sync_filename) updateSyncButtonLabel(job.sync_filename);
                autofillDuration(job.duration);
                break;
            }
        }
    } catch (e) {
        error.textContent = `Error: ${e.message}`;
        status.textContent = "";
        hideProgress();
    } finally {
        btn.disabled = false;
        runningJobId = "";
        document.getElementById("cancelBtn").style.display = "none";
    }
}

// Never clobber a value the user typed — only fill an empty field.
function autofillDuration(duration) {
    if (!duration || !isFinite(duration) || duration <= 0) return;
    const field = document.getElementById("lrclibDuration");
    if (!field) return;
    const current = parseFloat(field.value);
    if (current && current > 0 && field.value !== autoFilledDuration) return;
    field.value = Math.round(duration);
    autoFilledDuration = field.value;
    const hint = document.getElementById("lrclibDurationHint");
    if (hint) hint.textContent = `auto-filled from audio length (${duration.toFixed(1)}s)`;
    syncLrclibFields("lrclib");
}

function updateSyncButtonLabel(filename) {
    const btn = document.getElementById("syncBtn");
    if (btn) btn.textContent = `Download ${filename}`;
}

async function saveContent(content, filename, type = "text/plain") {
    // The native desktop build exposes a Save As dialog through pywebview.
    if (window.pywebview && window.pywebview.api && window.pywebview.api.save_file) {
        return await window.pywebview.api.save_file(filename, content);
    }
    saveBlob(new Blob([content], { type }), filename);
    return true;
}

function showPublishedId(status, id) {
    lastPublishedLrclibId = String(id || "");
    status.innerHTML = `Published! ID: <code>${escHtml(lastPublishedLrclibId)}</code> ` +
        `<button type="button" class="download-btn inline-action" onclick="copyPublishedLrclibId()">Copy ID</button>`;
}

async function copyPublishedLrclibId() {
    if (!lastPublishedLrclibId) return;
    try {
        await navigator.clipboard.writeText(lastPublishedLrclibId);
    } catch (e) {
        const box = document.createElement("textarea");
        box.value = lastPublishedLrclibId;
        document.body.appendChild(box);
        box.select();
        document.execCommand("copy");
        box.remove();
    }
}

function saveBlob(blob, filename) {
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = filename;
    // Some embedded browsers (including the desktop pywebview window) do not
    // start a download for an unattached anchor.  Attach it briefly so the
    // browser handles the click exactly like a normal download link.
    a.style.display = "none";
    document.body.appendChild(a);
    a.click();
    a.remove();
    // Revoking the object URL synchronously can cancel the download before
    // Chromium/WebView has consumed it.
    setTimeout(() => URL.revokeObjectURL(url), 1000);
}

function downloadLRC() {
    if (!lrcResult) return;
    saveContent(lrcResult, "lyrics.lrc", "text/plain");
}

async function downloadWords() {
    if (!lastJobId) return;
    if (document.getElementById("resultCard").style.display === "none") return;
    const status = document.getElementById("status");
    try {
        const response = await fetch(`/api/jobs/${lastJobId}/words`);
        if (!response.ok) {
            const detail = await response.text();
            throw new Error(detail || `Server error: ${response.status}`);
        }
        await saveContent(await response.text(), "words.json", "application/json");
    } catch (e) {
        if (status) status.textContent = `Words download failed: ${e.message}`;
    }
}

async function downloadSync() {
    if (!lastJobId) return;
    if (document.getElementById("resultCard").style.display === "none") return;
    const status = document.getElementById("status");
    try {
        const response = await fetch(`/api/jobs/${lastJobId}/sync`);
        if (!response.ok) {
            const detail = await response.text();
            throw new Error(detail || `Server error: ${response.status}`);
        }
        await saveContent(await response.text(), lastSyncFilename || "audio_sync.json", "application/json");
    } catch (e) {
        if (status) status.textContent = `Sync download failed: ${e.message}`;
    }
}

function setResultCredit(text, url) {
    const el = document.getElementById("resultCredit");
    if (!el) return;
    el.textContent = "";
    el.style.display = text ? "block" : "none";
    if (!text) return;
    let href = "";
    try {
        const parsed = new URL(url, window.location.origin);
        if (parsed.protocol === "http:" || parsed.protocol === "https:") href = parsed.href;
    } catch {
        // Invalid URLs fall back to plain credit text.
    }
    if (href) {
        const link = document.createElement("a");
        link.href = href;
        link.target = "_blank";
        link.rel = "noopener";
        link.textContent = text;
        el.appendChild(link);
    } else {
        el.textContent = text;
    }
}

function showExternalResult({ lrc, syncJson, syncFilename, badge, badgeText, credit, creditUrl }) {
    lrcResult = lrc || "";
    externalSyncJson = syncJson || "";
    externalSyncFilename = syncFilename || "";
    lastJobId = "";

    const resultCard = document.getElementById("resultCard");
    renderResult(lrcResult);
    resultCard.style.display = "block";
    if (badge) badge.textContent = badgeText || "";
    setResultCredit(credit || "", creditUrl || "");

    const wordsBtn = document.getElementById("wordsBtn");
    const syncBtn = document.getElementById("syncBtn");
    if (wordsBtn) wordsBtn.style.display = "none";
    if (syncBtn) {
        if (externalSyncJson) {
            syncBtn.style.display = "";
            syncBtn.onclick = downloadExternalSync;
            updateSyncButtonLabel(externalSyncFilename);
        } else {
            syncBtn.style.display = "none";
        }
    }
}

async function downloadExternalSync() {
    if (!externalSyncJson) return;
    await saveContent(externalSyncJson, externalSyncFilename || "external_sync.json", "application/json");
}

async function fetchOpenLyrics() {
    const status = document.getElementById("olStatus");
    const error = document.getElementById("olError");
    const badge = document.getElementById("olBadge");
    const btn = document.getElementById("olFetchBtn");
    const resultCard = document.getElementById("resultCard");
    const query = new URLSearchParams({
        title: document.getElementById("olTitle").value.trim(),
        artist: document.getElementById("olArtist").value.trim(),
        isrc: document.getElementById("olIsrc").value.trim(),
    });
    error.textContent = "";
    badge.textContent = "";
    btn.disabled = true;
    status.textContent = "Searching Open Lyrics servers...";
    try {
        const response = await fetch(`/api/openlyrics?${query}`);
        const data = await response.json().catch(() => ({}));
        if (!response.ok) throw new Error(data.error || `Server error: ${response.status}`);

        showExternalResult({
            lrc: data.lrc,
            syncJson: data.syncJson,
            syncFilename: "openlyrics_sync.json",
            badge,
            badgeText: data.timing === "word" ? "Word-timed: LRC + char sync" : "Line-timed: LRC only",
            credit: `Lyrics via Open Lyrics (${data.source})`,
            creditUrl: "https://github.com/ivLis-Studio/ivLyrics",
        });
        status.textContent = "Done! Scroll down to download or publish.";
        resultCard.scrollIntoView({ behavior: "smooth", block: "start" });
    } catch (e) {
        status.textContent = "";
        error.textContent = `Error: ${e.message}`;
    } finally {
        btn.disabled = false;
    }
}

async function fetchPaxsenix() {
    const input = document.getElementById("paxId").value.trim();
    const status = document.getElementById("paxStatus");
    const error = document.getElementById("paxError");
    const badge = document.getElementById("paxBadge");
    const btn = document.getElementById("paxFetchBtn");
    const resultCard = document.getElementById("resultCard");

    if (!input) {
        error.textContent = "Paste an Apple Music track URL or ID.";
        return;
    }
    error.textContent = "";
    if (badge) badge.textContent = "";
    btn.disabled = true;
    status.textContent = "Fetching from Paxsenix...";
    try {
        const response = await fetch(`/api/paxsenix?${new URLSearchParams({ id: input })}`);
        const data = await response.json().catch(() => ({}));
        if (!response.ok) throw new Error(data.error || `Server error: ${response.status}`);

        showExternalResult({
            lrc: data.lrc,
            syncJson: data.syncJson,
            syncFilename: "paxsenix_sync.json",
            badge,
            badgeText: data.timing === "word" ? "Word-timed: LRC + char sync" : "Line-timed: LRC only",
            credit: "Lyrics via Paxsenix",
            creditUrl: "https://lyrics.paxsenix.org",
        });
        status.textContent = "Done! Scroll down to download or publish.";
        resultCard.scrollIntoView({ behavior: "smooth", block: "start" });
    } catch (e) {
        status.textContent = "";
        error.textContent = `Error: ${e.message}`;
    } finally {
        btn.disabled = false;
    }
}

function formatDuration(seconds) {
    if (!seconds || !isFinite(seconds)) return "";
    const total = Math.round(Number(seconds));
    return `${Math.floor(total / 60)}:${String(total % 60).padStart(2, "0")}`;
}

function renderLrcRedHits(hits, append) {
    const box = document.getElementById("lrcredResults");
    if (!append) box.textContent = "";
    for (const hit of hits) {
        const button = document.createElement("button");
        button.type = "button";
        button.className = "lrcred-hit";

        const title = document.createElement("span");
        title.className = "lrcred-hit-title";
        title.textContent = hit.title || "Untitled";

        const meta = document.createElement("span");
        meta.className = "lrcred-hit-meta";
        meta.textContent = [hit.artist, hit.album, hit.year, formatDuration(hit.duration)]
            .filter(Boolean)
            .join(" · ");

        if (hit.byModel) {
            const model = document.createElement("span");
            model.className = "lrcred-model";
            model.textContent = typeof hit.byModel === "string" ? hit.byModel : "AI-synced";
            meta.appendChild(model);
        }

        button.append(title, meta);
        button.addEventListener("click", () => fetchLrcRed(hit.isrc || ""));
        box.appendChild(button);
    }
}

async function searchLrcRed(more = false) {
    const input = document.getElementById("lrcredQuery");
    const status = document.getElementById("lrcredSearchStatus");
    const error = document.getElementById("lrcredSearchError");
    const btn = document.getElementById("lrcredSearchBtn");
    const moreBtn = document.getElementById("lrcredMoreBtn");
    const query = more ? lrcredSearchQuery : input.value.trim();

    if (!more) {
        lrcredSearchQuery = query;
        lrcredSearchNext = null;
        document.getElementById("lrcredResults").textContent = "";
        moreBtn.style.display = "none";
    }
    error.textContent = "";
    btn.disabled = true;
    status.textContent = more
        ? "Loading more..."
        : (query ? "Searching lrc.red..." : "Loading featured tracks...");
    try {
        const params = new URLSearchParams({ q: query });
        if (more && lrcredSearchNext) params.set("after", lrcredSearchNext);
        const response = await fetch(`/api/lrcred/search?${params}`);
        const data = await response.json().catch(() => ({}));
        if (!response.ok) throw new Error(data.error || `Server error: ${response.status}`);

        renderLrcRedHits(data.hits || [], more);
        lrcredSearchNext = data.next || null;
        moreBtn.style.display = lrcredSearchNext ? "" : "none";
        const count = document.querySelectorAll("#lrcredResults .lrcred-hit").length;
        status.textContent = count ? `${count} result${count === 1 ? "" : "s"} loaded.` : "No results.";
    } catch (e) {
        status.textContent = "";
        error.textContent = `Error: ${e.message}`;
    } finally {
        btn.disabled = false;
    }
}

async function fetchLrcRed(raw = null) {
    const inputEl = document.getElementById("lrcredId");
    const value = (raw || inputEl.value).trim();
    if (raw) inputEl.value = raw;
    const status = document.getElementById("lrcredStatus");
    const error = document.getElementById("lrcredError");
    const badge = document.getElementById("lrcredBadge");
    const btn = document.getElementById("lrcredFetchBtn");
    const resultCard = document.getElementById("resultCard");

    if (!value) {
        error.textContent = "Paste an ISRC or lrc.red track URL, or pick a search result.";
        return;
    }
    error.textContent = "";
    if (badge) badge.textContent = "";
    btn.disabled = true;
    status.textContent = "Fetching from lrc.red...";
    try {
        const response = await fetch(`/api/lrcred?${new URLSearchParams({ id: value })}`);
        const data = await response.json().catch(() => ({}));
        if (!response.ok) throw new Error(data.error || `Server error: ${response.status}`);

        const credit = data.title
            ? `Lyrics from lrc.red: ${data.title}${data.artist ? ` — ${data.artist}` : ""}`
            : "Lyrics from lrc.red";
        showExternalResult({
            lrc: data.lrc,
            syncJson: data.syncJson,
            syncFilename: "lrcred_sync.json",
            badge,
            badgeText: data.timing === "word" ? "Word-timed: LRC + char sync" : "Line-timed: LRC only",
            credit,
            creditUrl: data.page,
        });
        status.textContent = "Done! Scroll down to download or publish.";
        resultCard.scrollIntoView({ behavior: "smooth", block: "start" });
    } catch (e) {
        status.textContent = "";
        error.textContent = `Error: ${e.message}`;
    } finally {
        btn.disabled = false;
    }
}

async function publishToLrclib() {
    const box = document.getElementById("lrclibLrc");
    const lrc = box ? box.value : "";
    const track = document.getElementById("lrclibTrack").value.trim();
    const artist = document.getElementById("lrclibArtist").value.trim();
    const duration = parseFloat(document.getElementById("lrclibDuration").value);
    const album = document.getElementById("lrclibAlbum").value.trim();
    const publishStatus = document.getElementById("lrclibStatus");
    const btn = document.getElementById("lrclibPublishBtn");
    const retryBtn = document.getElementById("lrclibRetryBtn");
    if (retryBtn) retryBtn.style.display = "none";

    if (!lrc.trim()) {
        // LRCLIB stores a track with no lyrics at all as instrumental, so
        // never let an empty box through.
        publishStatus.textContent = "Paste lyrics or load a file first.";
        return;
    }
    if (!track || !artist) {
        publishStatus.textContent = "Song name and artist are required.";
        return;
    }
    if (!duration || duration < 1 || duration > 3600) {
        publishStatus.textContent = "Enter a duration from 1 to 3600 seconds.";
        return;
    }
    const issues = updateLrcIssues();
    if (issues) {
        document.getElementById("lrclibIssues").textContent = `Fix timestamps before publishing: ${issues}.`;
        return;
    }

    publishStatus.textContent = "Publishing to LRCLIB (solving proof-of-work)...";
    btn.disabled = true;

    const formData = new FormData();
    formData.append("track", track);
    formData.append("artist", artist);
    formData.append("duration", duration);
    formData.append("lrc", lrc);
    if (album) formData.append("album", album);

    try {
        const send = async () => {
            const response = await fetch("/api/publish", {
                method: "POST",
                body: formData,
            });
            return [response, await response.json()];
        };
        let [response, data] = await send();
        if (response.status === 409 && data.status === "exists") {
            if (!window.confirm(`${data.message}.\n\nReplace it with your lyrics?`)) {
                publishStatus.textContent = `Not published. ${data.message}.`;
                return;
            }
            formData.append("replace", "true");
            [response, data] = await send();
        }
        if (!response.ok) {
            const extra = lrcIssuesText({ duplicates: data.duplicates, out_of_order: data.out_of_order }, lrc);
            if (extra) document.getElementById("lrclibIssues").textContent = extra;
            throw new Error((data.message || data.error || `Server error: ${response.status}`) + (extra ? ` (${extra})` : ""));
        }
        if (data.status === "published" && data.id) showPublishedId(publishStatus, data.id);
        else publishStatus.textContent = "Submitted — not yet visible on LRCLIB, retry search in a bit.";
        // Mirrors is_synced in lrclib.py: a tag has to start a line.
        if (!lrc.split("\n").some((line) => line.trim().search(TIME_TAG_RE) === 0)) publishStatus.append(" (as plain lyrics: no timestamps found)");
        if (!data.id && retryBtn) retryBtn.style.display = "block";
    } catch (e) {
        publishStatus.textContent = `Publish failed: ${e.message}`;
    } finally {
        btn.disabled = false;
    }
}

async function retryLookup() {
    const track = document.getElementById("lrclibTrack").value.trim();
    const artist = document.getElementById("lrclibArtist").value.trim();
    const duration = parseFloat(document.getElementById("lrclibDuration").value);
    const publishStatus = document.getElementById("lrclibStatus");
    const retryBtn = document.getElementById("lrclibRetryBtn");

    publishStatus.textContent = "Checking LRCLIB for ID...";
    try {
        if (!duration || !isFinite(duration) || duration <= 0) {
            const params = new URLSearchParams({ artist_name: artist, track_name: track });
            const response = await fetch(`/api/search?${params}`);
            const data = await response.json().catch(() => ([]));
            if (!response.ok) {
                throw new Error(data.error || `Server error: ${response.status}`);
            }
            const list = Array.isArray(data) ? data : [];
            publishStatus.textContent = `Found ${list.length} result(s), add duration to confirm ID.`;
            return;
        }
        const params = new URLSearchParams({ artist, track, duration });
        const response = await fetch(`/api/lookup?${params}`);
        const data = await response.json();
        if (!response.ok) {
            throw new Error(data.error || `Server error: ${response.status}`);
        }
        if (data.id) showPublishedId(publishStatus, data.id);
        else publishStatus.textContent = "Submitted — not yet visible on LRCLIB, retry search in a bit.";
        if (data.id && retryBtn) retryBtn.style.display = "none";
    } catch (e) {
        publishStatus.textContent = `Still not on LRCLIB: ${e.message} — wait a bit and retry.`;
    }
}

function escHtml(s) {
    return String(s ?? "").replace(/[&<>"']/g, (c) => ({
        "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
    }[c]));
}

async function searchLrclib() {
    const val = (id, fb) => document.getElementById(id)?.value.trim() || document.getElementById(fb)?.value.trim() || "";
    const artist = val("searchArtist", "lrclibArtist");
    const track = val("searchTrack", "lrclibTrack");
    const durRaw = val("searchDuration", "lrclibDuration");
    const duration = parseFloat(durRaw);
    const hasDuration = durRaw !== "" && isFinite(duration) && duration > 0;
    // If the song-name field holds a pure number, treat it as an LRCLIB id.
    const lrclibId = /^\d+$/.test(track) ? track : "";
    const status = document.getElementById("checkStatus");
    const error = document.getElementById("checkError");
    const results = document.getElementById("checkResults");
    const btn = document.getElementById("checkSearchBtn");

    if (!lrclibId && (!artist || !track)) {
        error.textContent = "Artist and song name are required (or provide an LRCLIB ID).";
        return;
    }
    error.textContent = "";
    results.innerHTML = "";
    status.textContent = "Searching LRCLIB...";
    btn.disabled = true;
    try {
        let list = [];
        let publishedId = null;
        let possibleId = null;
        if (lrclibId) {
            const response = await fetch(`/api/lookup?id=${encodeURIComponent(lrclibId)}`);
            const data = await response.json().catch(() => ({}));
            if (!response.ok) throw new Error(data.error || `Server error: ${response.status}`);
            list = [data];
            publishedId = data.id ?? null;
        } else {
            const params = new URLSearchParams({ artist_name: artist, track_name: track });
            const response = await fetch(`/api/search?${params}`);
            const data = await response.json().catch(() => ([]));
            if (!response.ok) throw new Error(data.error || `Server error: ${response.status}`);
            list = Array.isArray(data) ? data : [];
            if (hasDuration) {
                list = list.slice().sort((a, b) =>
                    Math.abs((a.duration || 0) - duration) - Math.abs((b.duration || 0) - duration));
            }
            if (hasDuration) {
                try {
                    const lookupParams = new URLSearchParams({ artist, track, duration });
                    const lookupResp = await fetch(`/api/lookup?${lookupParams}`);
                    if (lookupResp.ok) {
                        const lookupData = await lookupResp.json();
                        publishedId = lookupData.id ?? null;
                    }
                } catch (e) {
                }
                if (publishedId === null && list.length) {
                    const best = list[0];
                    if (best.duration != null && Math.abs(best.duration - duration) <= 2 && best.id != null) {
                        try {
                            const confirmResp = await fetch(`/api/lookup?${new URLSearchParams({ id: best.id })}`);
                            if (confirmResp.ok) {
                                const confirmData = await confirmResp.json();
                                publishedId = confirmData.id ?? null;
                            } else {
                                possibleId = best.id;
                            }
                        } catch (e) {
                            possibleId = best.id;
                        }
                    }
                }
            }
        }
        if (!list.length) {
            status.textContent = "No matches found.";
            return;
        }
        status.textContent = `${list.length} match${list.length === 1 ? "" : "es"} found.`;
        lastLrclibSearchResults = list;
        results.innerHTML = list.map((r, i) => {
            const synced = !!((r.syncedLyrics || "").trim());
            const isPub = publishedId !== null && r.id === publishedId;
            const isPoss = !isPub && publishedId === null && possibleId !== null && r.id === possibleId;
            const hl = isPub ? " published" : "";
            const dur = r.duration != null ? `${escHtml(Math.round(r.duration))}s` : "—";
            const lrc = escHtml((r.syncedLyrics || r.plainLyrics || "").trim());
            return `<div class="check-row${hl}" role="button" tabindex="0" onclick="toggleLrclibDetail(${i})" onkeydown="if (event.key === 'Enter' || event.key === ' ') { event.preventDefault(); this.click(); }"><strong>${escHtml(r.trackName)}` +
                `</strong> — ${escHtml(r.artistName)}<br>` +
                `<span class="hint">ID: ${escHtml(r.id)} · ${escHtml(r.albumName || "no album")} · ${dur} · ` +
                `${synced ? "synced" : "plain only"}${isPoss ? " · possible match (unconfirmed)" : ""}</span></div>` +
                `<div class="check-detail" id="checkDetail-${i}" style="display:none;">` +
                `<label>Full LRC (LRCLIB id: ${escHtml(r.id)})</label>` +
                `<textarea readonly>${lrc}</textarea>` +
                `<div style="margin-top:0.5rem;"><button class="download-btn" onclick="event.stopPropagation(); copyLrclibId(${i})">Copy LRCLIB ID</button></div>` +
                `</div>`;
        }).join("");
    } catch (e) {
        status.textContent = "";
        error.textContent = `Error: ${e.message}`;
    } finally {
        btn.disabled = false;
    }
}

function toggleLrclibDetail(i) {
    const detail = document.getElementById("checkDetail-" + i);
    if (!detail) return;
    const willShow = detail.style.display === "none" || detail.style.display === "";
    document.querySelectorAll(".check-detail").forEach((el) => {
        if (el !== detail) el.style.display = "none";
    });
    detail.style.display = willShow ? "block" : "none";
}

async function copyLrclibId(i) {
    const r = lastLrclibSearchResults[i];
    if (!r || r.id == null) return;
    try {
        await navigator.clipboard.writeText(String(r.id));
    } catch (e) {
        const ta = document.createElement("textarea");
        ta.value = String(r.id);
        document.body.appendChild(ta);
        ta.select();
        document.execCommand("copy");
        document.body.removeChild(ta);
    }
}
