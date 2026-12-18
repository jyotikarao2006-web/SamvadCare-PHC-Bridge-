(() => {
  const box = document.querySelector(".composer"); if (!box) return;
  const tl = document.getElementById("timeline"), text = document.getElementById("text"),
        status = document.getElementById("status"), mic = document.getElementById("mic"),
        send = document.getElementById("send"), note = document.getElementById("note"),
        qp = document.getElementById("quick-prompts"), pp = document.getElementById("patient-prompts"),
        autospeak = document.getElementById("autospeak"), reviewSpeech = document.getElementById("review-speech"),
        reviewBar = document.getElementById("voice-review-bar"), playRecBtn = document.getElementById("play-rec"),
        speakPreviewBtn = document.getElementById("speak-preview"), clearRecBtn = document.getElementById("clear-rec");
  const BCP = {hi: "hi-IN", bn: "bn-IN", mr: "mr-IN", ta: "ta-IN", te: "te-IN", kn: "kn-IN", en: "en-IN"};
  let sender = "patient", rec = null, chunks = [], busy = false, timer = null, secs = 0, activeAudio = null;
  let reviewBlob = null, reviewFilename = "speech.wav", reviewObjUrl = null;

  if (autospeak) {
    try {
      const saved = localStorage.getItem("phc_autospeak");
      if (saved !== null) autospeak.checked = saved === "1";
      autospeak.addEventListener("change", () => localStorage.setItem("phc_autospeak", autospeak.checked ? "1" : "0"));
    } catch (e) {}
  }

  if (reviewSpeech) {
    try {
      const savedRev = localStorage.getItem("phc_review_speech");
      if (savedRev !== null) reviewSpeech.checked = savedRev === "1";
      reviewSpeech.addEventListener("change", () => localStorage.setItem("phc_review_speech", reviewSpeech.checked ? "1" : "0"));
    } catch (e) {}
  }

  function findVoice(lang) {
    if (!("speechSynthesis" in window) || !BCP[lang]) return null;
    const vs = speechSynthesis.getVoices(), code = BCP[lang].toLowerCase();
    return vs.find(v => v.lang.replace("_", "-").toLowerCase() === code) ||
           vs.find(v => v.lang.toLowerCase().startsWith(lang));
  }

  if ("speechSynthesis" in window) speechSynthesis.onvoiceschanged = () => {};

  function stopSpeaking() {
    if ("speechSynthesis" in window) speechSynthesis.cancel();
    if (activeAudio) { activeAudio.pause(); activeAudio = null; }
  }

  async function speakAudioFallback(audioUrl, btn) {
    if (!audioUrl) return false;
    try {
      const r = await fetch(audioUrl);
      if (!r.ok) return false;
      const objUrl = URL.createObjectURL(await r.blob());
      const a = new Audio(objUrl);
      activeAudio = a;
      a.onended = () => {
        URL.revokeObjectURL(objUrl);
        if (activeAudio === a) activeAudio = null;
        if (btn) btn.textContent = "▶ Speak";
      };
      a.onerror = () => {
        URL.revokeObjectURL(objUrl);
        if (btn) btn.textContent = "▶ Speak";
      };
      await a.play();
      return true;
    } catch (e) {
      return false;
    }
  }

  async function speakPatient(translatedText, lang, audioUrl, btn) {
    if (!translatedText || translatedText.startsWith("[Translation not available")) return;
    stopSpeaking();
    if (btn) btn.textContent = "Speaking...";
    const v = findVoice(lang);
    if (v) {
      const u = new SpeechSynthesisUtterance(translatedText);
      u.voice = v;
      u.lang = v.lang;
      u.rate = 0.92;
      u.onend = () => { if (btn) btn.textContent = "▶ Speak"; };
      u.onerror = async () => {
        const ok = await speakAudioFallback(audioUrl, btn);
        if (!ok && btn) btn.textContent = "▶ Speak";
      };
      speechSynthesis.speak(u);
      return;
    }
    const ok = await speakAudioFallback(audioUrl, btn);
    if (!ok) {
      if (btn) btn.textContent = "▶ Speak";
      status.textContent = `Voice unavailable offline for ${box.dataset.langName || lang}. Message shown on Patient Screen.`;
    }
  }

  // Convert the browser recording to 16 kHz mono 16-bit WAV so the server needs no ffmpeg/PyAV.
  async function toWav16k(blob) {
    const AC = window.AudioContext || window.webkitAudioContext;
    const ctx = new AC();
    try {
      const buf = await ctx.decodeAudioData(await blob.arrayBuffer());
      const off = new OfflineAudioContext(1, Math.max(1, Math.ceil(buf.duration * 16000)), 16000);
      const src = off.createBufferSource();
      src.buffer = buf;
      src.connect(off.destination);
      src.start();
      const pcm = (await off.startRendering()).getChannelData(0);
      const v = new DataView(new ArrayBuffer(44 + pcm.length * 2));
      const w = (o, t) => { for (let i = 0; i < t.length; i++) v.setUint8(o + i, t.charCodeAt(i)); };
      w(0, "RIFF"); v.setUint32(4, 36 + pcm.length * 2, true); w(8, "WAVEfmt "); v.setUint32(16, 16, true);
      v.setUint16(20, 1, true); v.setUint16(22, 1, true); v.setUint32(24, 16000, true); v.setUint32(28, 32000, true);
      v.setUint16(32, 2, true); v.setUint16(34, 16, true); w(36, "data"); v.setUint32(40, pcm.length * 2, true);
      for (let i = 0; i < pcm.length; i++) {
        const s = Math.max(-1, Math.min(1, pcm[i]));
        v.setInt16(44 + i * 2, s < 0 ? s * 0x8000 : s * 0x7FFF, true);
      }
      return new Blob([v], {type: "audio/wav"});
    } finally {
      ctx.close().catch(() => {});
    }
  }

  function pickMime() {
    if (typeof MediaRecorder === "undefined" || !MediaRecorder.isTypeSupported) return "";
    const prefs = ["audio/webm;codecs=opus", "audio/webm", "audio/mp4", "audio/ogg;codecs=opus"];
    return prefs.find(t => MediaRecorder.isTypeSupported(t)) || "";
  }

  function fmtTime(s) {
    return Math.floor(s / 60) + ":" + String(s % 60).padStart(2, "0");
  }

  function stopTimer() {
    if (timer) { clearInterval(timer); timer = null; }
  }

  async function pollSidebar(mid) {
    const base = box.dataset.sidebarUrl;
    if (!base || !mid) return;
    for (let i = 0; i < 45; i++) {
      await new Promise(r => setTimeout(r, 1200));
      try {
        const res = await fetch(`${base}?mid=${encodeURIComponent(mid)}`, {headers: {"Accept": "application/json"}});
        if (!res.ok) break;
        const data = await res.json();
        if (data.done) {
          note.innerHTML = data.sidebar;
          if (data.message) {
            const card = tl.querySelector(`.msg[data-mid="${mid}"]`);
            if (card) card.outerHTML = data.message;
          }
          if (!busy) status.textContent = "";
          break;
        }
      } catch (e) {
        break;
      }
    }
  }

  tl.scrollTop = tl.scrollHeight;
  box.querySelectorAll(".seg button").forEach(b => b.onclick = () => {
    if (rec || busy) return;
    sender = b.dataset.s;
    box.querySelectorAll(".seg button").forEach(x => x.classList.toggle("on", x === b));
    text.placeholder = sender === "patient" ? "Patient speaks or types..." : "Type the doctor's reply in English...";
    send.textContent = sender === "patient" && box.dataset.sendLocal ? `Send · ${box.dataset.sendLocal}` : "Send";
    if (qp) qp.hidden = sender !== "doctor";
    if (pp) pp.hidden = sender !== "patient";
  });

  function clearReviewAudio() {
    if (reviewObjUrl) { URL.revokeObjectURL(reviewObjUrl); reviewObjUrl = null; }
    reviewBlob = null;
    if (reviewBar) reviewBar.hidden = true;
  }

  if (playRecBtn) {
    playRecBtn.onclick = async () => {
      if (!reviewObjUrl) return;
      stopSpeaking();
      const a = new Audio(reviewObjUrl);
      activeAudio = a;
      playRecBtn.textContent = "Playing...";
      const reset = () => {
        if (activeAudio === a) activeAudio = null;
        playRecBtn.textContent = "▶ Play recording";
      };
      a.onended = reset;
      a.onerror = reset;
      try { await a.play(); } catch (e) { reset(); }
    };
  }

  if (speakPreviewBtn) {
    speakPreviewBtn.onclick = async () => {
      const val = text.value.trim();
      if (!val) return;
      const lang = sender === "patient" ? box.dataset.lang : "en";
      stopSpeaking();
      speakPreviewBtn.textContent = "Speaking...";
      const v = findVoice(lang);
      if (v) {
        const u = new SpeechSynthesisUtterance(val);
        u.voice = v; u.lang = v.lang; u.rate = 0.92;
        u.onend = () => { speakPreviewBtn.textContent = "🔊 Hear transcript"; };
        u.onerror = () => { speakPreviewBtn.textContent = "🔊 Hear transcript"; };
        speechSynthesis.speak(u);
        return;
      }
      if (box.dataset.voicePreviewUrl) {
        try {
          const fd = new FormData();
          fd.append("text", val);
          fd.append("sender", sender);
          const r = await fetch(box.dataset.voicePreviewUrl, {method: "POST", body: fd, headers: {"X-CSRFToken": box.dataset.csrf}});
          if (r.ok) {
            const u = URL.createObjectURL(await r.blob());
            const a = new Audio(u);
            activeAudio = a;
            a.onended = () => { URL.revokeObjectURL(u); if (activeAudio === a) activeAudio = null; speakPreviewBtn.textContent = "🔊 Hear transcript"; };
            a.onerror = () => { URL.revokeObjectURL(u); speakPreviewBtn.textContent = "🔊 Hear transcript"; };
            await a.play();
            return;
          }
        } catch (e) {}
      }
      speakPreviewBtn.textContent = "🔊 Hear transcript";
      status.textContent = "Browser/offline voice is unavailable for this language.";
    };
  }

  if (clearRecBtn) {
    clearRecBtn.onclick = () => {
      stopSpeaking();
      text.value = "";
      clearReviewAudio();
      status.textContent = "";
      text.focus();
    };
  }

  if (qp) {
    qp.addEventListener("click", e => {
      const btn = e.target.closest(".qp");
      if (!btn || busy) return;
      text.value = btn.dataset.q;
      text.focus();
    });
  }

  if (pp) {
    pp.addEventListener("click", e => {
      const btn = e.target.closest(".qp");
      if (!btn || busy) return;
      const cur = text.value.trim();
      text.value = cur ? `${cur}, ${btn.dataset.phrase || btn.dataset.q}` : btn.dataset.q;
      text.focus();
    });
  }

  tl.addEventListener("click", async e => {
    const speakBtn = e.target.closest(".msg-speak-btn");
    if (speakBtn) {
      speakPatient(speakBtn.dataset.text, speakBtn.dataset.lang, speakBtn.dataset.audio, speakBtn);
      return;
    }
    const editBtn = e.target.closest(".msg-edit-btn");
    if (editBtn) {
      const card = editBtn.closest(".msg");
      if (!card || card.querySelector(".msg-edit-box")) return;
      const origEl = card.querySelector(".orig");
      const wrap = document.createElement("div");
      wrap.className = "msg-edit-box";
      const ta = document.createElement("textarea");
      ta.rows = 2;
      ta.value = origEl ? origEl.textContent.trim() : "";
      const bar = document.createElement("div");
      bar.className = "row mt-1";
      bar.innerHTML = '<button type="button" class="btn primary sm save-edit">Save &amp; re-translate</button><button type="button" class="btn ghost sm cancel-edit">Cancel</button>';
      wrap.appendChild(ta);
      wrap.appendChild(bar);
      origEl.hidden = true;
      origEl.after(wrap);
      editBtn.hidden = true;
      ta.focus();
      bar.querySelector(".cancel-edit").onclick = () => {
        wrap.remove();
        origEl.hidden = false;
        editBtn.hidden = false;
      };
      bar.querySelector(".save-edit").onclick = async () => {
        const val = ta.value.trim();
        if (!val) return;
        const saveBtn = bar.querySelector(".save-edit");
        saveBtn.disabled = true;
        saveBtn.textContent = "Translating...";
        const fd = new FormData();
        fd.append("text", val);
        try {
          const r = await fetch(editBtn.dataset.editUrl, {method: "POST", body: fd, headers: {"X-CSRFToken": box.dataset.csrf}});
          const j = await r.json();
          if (!r.ok) { alert(j.error || "Could not update."); saveBtn.disabled = false; saveBtn.textContent = "Save & re-translate"; return; }
          card.outerHTML = j.message;
          note.innerHTML = j.sidebar;
        } catch (err) {
          alert("Connection problem. Please try again.");
          saveBtn.disabled = false;
          saveBtn.textContent = "Save & re-translate";
        }
      };
    }
  });

  async function post(fd, activeSender, label) {
    fd.append("sender", activeSender);
    if (activeSender === "patient") fd.append("async_extract", "1");
    busy = true;
    send.disabled = true;
    mic.disabled = true;
    status.textContent = label || "Translating...";
    try {
      const r = await fetch(box.dataset.url, {method: "POST", body: fd, headers: {"X-CSRFToken": box.dataset.csrf}});
      const j = await r.json();
      if (!r.ok) { status.textContent = j.error || "Something went wrong."; return; }
      document.getElementById("hint")?.remove();
      tl.insertAdjacentHTML("beforeend", j.message);
      tl.scrollTop = tl.scrollHeight;
      if (activeSender === "patient") note.innerHTML = j.sidebar;
      text.value = "";
      clearReviewAudio();
      if (j.extracting && j.mid) {
        status.textContent = "Translated. Updating clinical note...";
        pollSidebar(j.mid);
      } else {
        status.textContent = "";
      }
      if (activeSender === "doctor" && j.translated_text && (!autospeak || autospeak.checked)) {
        const lastSpeakBtn = tl.querySelector(".msg.doctor:last-child .msg-speak-btn");
        speakPatient(j.translated_text, j.target_lang || box.dataset.lang, j.voice_url, lastSpeakBtn);
      }
    } catch (e) {
      status.textContent = "Connection problem. Please try again.";
    } finally {
      busy = false;
      send.disabled = false;
      mic.disabled = false;
    }
  }

  send.onclick = () => {
    if (busy || !text.value.trim()) return;
    const fd = new FormData();
    fd.append("text", text.value);
    if (reviewBlob) fd.append("audio", reviewBlob, reviewFilename);
    post(fd, sender);
  };

  text.addEventListener("keydown", e => {
    if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); send.click(); }
  });

  mic.onclick = async () => {
    if (busy) return;
    if (rec && rec.state === "recording") { rec.stop(); return; }
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia || typeof MediaRecorder === "undefined") {
      status.textContent = "Microphone recording is not supported in this browser.";
      return;
    }
    const activeSender = sender;
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: {channelCount: 1, echoCancellation: true, noiseSuppression: true, autoGainControl: true}
      });
      const mime = pickMime();
      rec = mime ? new MediaRecorder(stream, {mimeType: mime}) : new MediaRecorder(stream);
      chunks = [];
      rec.ondataavailable = e => { if (e.data && e.data.size > 0) chunks.push(e.data); };
      rec.onstop = async () => {
        stopTimer();
        stream.getTracks().forEach(t => t.stop());
        mic.classList.remove("rec");
        const recMime = (rec && rec.mimeType) || mime || "audio/webm";
        rec = null;
        if (!chunks.length) {
          status.textContent = "No audio captured. Hold/speak a bit longer and try again.";
          return;
        }
        const raw = new Blob(chunks, {type: recMime});
        if (!raw.size) {
          status.textContent = "No audio captured. Please check your microphone.";
          return;
        }
        status.textContent = "Converting audio...";
        const fd = new FormData();
        let uploadBlob = raw;
        let uploadName = "speech." + (recMime.includes("mp4") ? "mp4" : recMime.includes("ogg") ? "ogg" : "webm");
        try {
          uploadBlob = await toWav16k(raw);
          uploadName = "speech.wav";
        } catch (e) {}
        fd.append("audio", uploadBlob, uploadName);
        if (reviewSpeech && reviewSpeech.checked && box.dataset.transcribeUrl) {
          fd.append("sender", activeSender);
          busy = true; send.disabled = true; mic.disabled = true;
          status.textContent = "Transcribing for review...";
          try {
            const r = await fetch(box.dataset.transcribeUrl, {method: "POST", body: fd, headers: {"X-CSRFToken": box.dataset.csrf}});
            const j = await r.json();
            if (!r.ok) { status.textContent = j.error || "Nothing was recognised."; return; }
            const cur = text.value.trim();
            text.value = cur ? `${cur} ${j.text}` : j.text;
            clearReviewAudio();
            reviewBlob = uploadBlob;
            reviewFilename = uploadName;
            reviewObjUrl = URL.createObjectURL(uploadBlob);
            if (reviewBar) reviewBar.hidden = false;
            text.focus();
            status.textContent = "Play recording, hear transcript, or edit before pressing Send.";
          } catch (e) {
            status.textContent = "Connection problem. Please try again.";
          } finally {
            busy = false; send.disabled = false; mic.disabled = false;
          }
          return;
        }
        post(fd, activeSender, "Transcribing & translating...");
      };
      rec.start(250);
      mic.classList.add("rec");
      secs = 0;
      status.textContent = "Recording 0:00 — click mic again to stop";
      stopTimer();
      timer = setInterval(() => {
        secs += 1;
        status.textContent = `Recording ${fmtTime(secs)} — click mic again to stop`;
      }, 1000);
    } catch (e) {
      status.textContent = "Microphone not available (use http://localhost or *.localhost, or allow mic access).";
    }
  };
})();
