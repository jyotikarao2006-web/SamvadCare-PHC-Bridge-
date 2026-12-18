(() => {
  const box = document.getElementById("tests"); if (!box) return;
  const out = document.getElementById("out");
  box.querySelectorAll("button[data-t]").forEach(b => b.onclick = async () => {
    b.disabled = true; out.textContent = "Working... (the first run can take a few minutes)";
    try {
      const r = await fetch(`/system/test/${b.dataset.t}/`, {method: "POST", headers: {"X-CSRFToken": box.dataset.csrf}});
      const j = await r.json();
      out.textContent = (j.ok ? "OK\n" : "NOT WORKING\n") + j.lines.join("\n");
    } catch (e) { out.textContent = "Test failed: " + e; }
    b.disabled = false;
  });
})();
