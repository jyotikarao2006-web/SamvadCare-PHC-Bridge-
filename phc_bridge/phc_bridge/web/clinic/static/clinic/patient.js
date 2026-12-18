(() => {
  const root = document.getElementById("screen"); if (!root) return;
  const LANG = root.dataset.lang, NAME = root.dataset.name, feed = document.getElementById("feed"),
        note = document.getElementById("note"), autoBtn = document.getElementById("autospeak-btn");
  const BCP = {hi: "hi-IN", bn: "bn-IN", mr: "mr-IN", ta: "ta-IN", te: "te-IN", kn: "kn-IN"};
  const esc = s => s.replace(/[&<>"]/g, c => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;"}[c]));
  let autoSpeak = false, seenIds = new Set(), initialLoad = true;
  if (autoBtn) {
    autoBtn.onclick = () => {
      autoSpeak = !autoSpeak;
      autoBtn.setAttribute("aria-pressed", String(autoSpeak));
      autoBtn.classList.toggle("primary", autoSpeak);
      autoBtn.innerHTML = autoSpeak ? "&#128266; Auto-speak: On" : "&#128266; Auto-speak: Off";
      if (autoSpeak && "speechSynthesis" in window) speechSynthesis.getVoices();
    };
  }
  function voice() {
    const vs = speechSynthesis.getVoices(), code = BCP[LANG].toLowerCase();
    return vs.find(v => v.lang.replace("_", "-").toLowerCase() === code) || vs.find(v => v.lang.toLowerCase().startsWith(LANG));
  }
  function speakBrowser(t) {
    const v = voice(); if (!v) return false;
    speechSynthesis.cancel(); const u = new SpeechSynthesisUtterance(t); u.voice = v; u.lang = v.lang; u.rate = 0.9;
    speechSynthesis.speak(u); return true;
  }
  async function speakText(text, audioUrl) {
    note.textContent = "";
    if (speakBrowser(text)) return;
    if (audioUrl) {
      try {
        const r = await fetch(audioUrl); if (!r.ok) throw 0;
        await new Audio(URL.createObjectURL(await r.blob())).play(); return;
      } catch (e) {}
    }
    note.textContent = "Voice is not available on this device for " + NAME + ". Please read the message, or ask your doctor.";
  }
  function listen(btn) {
    speakText(btn.dataset.text, btn.dataset.audio);
  }
  let last = "";
  async function refresh() {
    try {
      const j = await (await fetch(root.dataset.feed, {headers: {"Accept": "application/json"}})).json();
      const sig = JSON.stringify(j); if (sig === last) return; last = sig;
      let h = "", newest = null;
      j.messages.forEach(m => { if (!m.text) return;
        if (!initialLoad && !seenIds.has(m.id)) newest = m;
        seenIds.add(m.id);
        h += `<div class="big-card"><div class="t" lang="${LANG}">${esc(m.text)}</div><div class="en">${esc(m.english)}</div>
        <button class="btn primary listen" data-text="${esc(m.text)}" data-audio="${m.audio_url}">&#9654; Listen</button></div>`; });
      initialLoad = false;
      if (j.rx) {
        const lines = j.rx.lines.map(l => `<li lang="${LANG}"><b>${esc(l.medicine)}</b> - ${esc(l.how)}</li>`).join("");
        const spoken = j.rx.lines.map(l => l.medicine + ". " + l.how).join(". ") + (j.rx.advice ? ". " + j.rx.advice : "");
        h += `<div class="big-card"><h3>Your medicines</h3><ul class="rxlist">${lines}</ul>
          ${j.rx.advice ? `<p class="t" lang="${LANG}">${esc(j.rx.advice)}</p>` : ""}
          ${j.rx.follow_up ? `<p class="muted">Next visit: ${esc(j.rx.follow_up)}</p>` : ""}
          <button class="btn primary listen" data-text="${esc(spoken)}">&#9654; Listen</button></div>`;
      }
      feed.innerHTML = h || '<p class="empty">Your doctor\'s messages will appear here.</p>';
      if (autoSpeak && newest) speakText(newest.text, newest.audio_url);
    } catch (e) {}
  }
  feed.addEventListener("click", e => { const b = e.target.closest(".listen"); if (b) listen(b); });
  if ("speechSynthesis" in window) speechSynthesis.onvoiceschanged = () => {};
  refresh(); setInterval(refresh, 4000);
})();
