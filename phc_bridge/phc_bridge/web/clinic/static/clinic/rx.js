(() => {
  const form = document.getElementById("rxform"); if (!form) return;
  const rows = document.getElementById("rows"), tpl = document.getElementById("rowtpl");
  document.getElementById("addrow").onclick = () => rows.appendChild(tpl.content.cloneNode(true));
  rows.addEventListener("click", e => {
    if (e.target.closest(".rm") && rows.children.length > 1) e.target.closest("tr").remove();
  });
  const btn = document.getElementById("tbtn");
  btn.onclick = async () => {
    const t = document.getElementById("advice_en").value.trim(); if (!t) return;
    btn.disabled = true; btn.textContent = "Translating...";
    const fd = new FormData(); fd.append("text", t);
    const csrf = form.querySelector("[name=csrfmiddlewaretoken]").value;
    try {
      const r = await fetch(form.dataset.translate, {method: "POST", body: fd, headers: {"X-CSRFToken": csrf}});
      const j = await r.json();
      if (r.ok) document.getElementById("advice_local").value = j.text; else alert(j.error || "Could not translate.");
    } catch (e) { alert("Connection problem."); }
    btn.disabled = false; btn.textContent = "Translate";
  };
})();
