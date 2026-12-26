"use strict";
const $ = id => document.getElementById(id);
const strip = $("strip"), canvas = $("canvas"), action = $("action");
let groups = {photos: [], trash: []};
let group = "photos", index = 0, busy = false, toastTimer;
const positions = {photos: 0, trash: 0};
const items = () => groups[group];
const current = () => items()[index];

async function request(path, post = false) {
  const response = await fetch(path, post ? {method: "POST", headers: {"X-Panel": "1"}} : {});
  const data = await response.json();
  if (!response.ok) throw new Error(data.error);
  return data;
}

function notify(text, undo = null) {
  clearTimeout(toastTimer);
  $("toast").querySelector("span").textContent = text;
  $("undoButton").hidden = !undo;
  $("undoButton").onclick = undo;
  $("toast").hidden = false;
  toastTimer = setTimeout(() => { $("toast").hidden = true; }, 6000);
}

function updateControls() {
  const img = canvas.firstElementChild;
  $("prev").disabled = busy || index === 0;
  $("next").disabled = busy || index >= items().length - 1;
  $("zoom").disabled = !img?.naturalWidth;
  action.disabled = busy || !current() || !img?.complete;
  for (const id of ["photos", "trash", "reloadList", "undoButton"]) $(id).disabled = busy;
}

function zoom(on) {
  canvas.classList.toggle("enlarged", on);
  $("zoom").querySelector("span").textContent = on ? "Dopasuj" : "Powiększ";
  canvas.scrollLeft = (canvas.scrollWidth - canvas.clientWidth) / 2;
  canvas.scrollTop = (canvas.scrollHeight - canvas.clientHeight) / 2;
}

function selectPhoto(n) {
  index = Math.max(0, Math.min(n, items().length - 1));
  positions[group] = index;
  const item = current();
  $("number").textContent = item ? index + 1 : 0;
  $("total").textContent = items().length;
  $("name").textContent = $("name").title = item?.name || "";
  $("meta").textContent = "";
  canvas.replaceChildren();
  zoom(false);
  $("message").hidden = false;
  if (!item) {
    $("message").textContent = group === "trash" ? "Kosz jest pusty" : "Brak zdjęć w input/. Dodaj pliki i odśwież listę.";
    updateControls();
    return;
  }
  strip.querySelector("[aria-current]")?.removeAttribute("aria-current");
  const thumb = strip.children[index];
  thumb.setAttribute("aria-current", "true");
  thumb.scrollIntoView({block: "nearest", inline: "center"});
  $("message").textContent = "Wczytywanie…";
  const image = new Image();
  image.alt = item.name;
  image.hidden = true;
  image.onload = image.onerror = () => {
    if (canvas.firstElementChild !== image) return;
    if (image.naturalWidth) {
      image.hidden = false;
      $("message").hidden = true;
      const size = item.size < 1048576 ? Math.ceil(item.size / 1024) + " KB"
        : (item.size / 1048576).toFixed(1).replace(".", ",") + " MB";
      $("meta").textContent = image.naturalWidth + " × " + image.naturalHeight + " px  ·  " + size;
    } else {
      $("message").textContent = "Nie można wyświetlić zdjęcia. Spróbuj odświeżyć listę.";
    }
    updateControls();
  };
  image.onclick = () => zoom(!canvas.classList.contains("enlarged"));
  canvas.append(image);
  image.src = "/photo/" + item.id;
  updateControls();
}

function render(n) {
  for (const id of ["photos", "trash"]) {
    $(id).setAttribute("aria-pressed", String(group === id));
    $(id).querySelector("span").textContent = groups[id].length;
  }
  const trash = group === "trash";
  action.classList.toggle("restore", trash);
  action.querySelector("use").setAttribute("href", trash ? "#undo" : "#bin");
  action.querySelector("span").textContent = trash ? "Przywróć" : "Usuń";
  action.title = trash ? "Przywróć do input/" : "Przenieś do kosza (Delete)";
  strip.replaceChildren(...items().map((item, i) => {
    const button = document.createElement("button");
    button.title = item.name;
    button.setAttribute("aria-label", "Zdjęcie " + (i + 1));
    button.onclick = () => { if (!busy) selectPhoto(i); };
    const mini = new Image();
    mini.alt = "";
    mini.loading = "lazy";
    mini.src = "/thumb/" + item.id;
    button.append(mini);
    return button;
  }));
  selectPhoto(n);
}

async function reload() {
  if (busy) return;
  busy = true;
  updateControls();
  const id = current()?.id;
  try {
    groups = await request("/api/list");
    const found = items().findIndex(it => it.id === id);
    render(found < 0 ? index : found);
  } catch (error) {
    $("message").textContent = "Błąd wczytywania listy zdjęć.";
    notify(error.message);
  } finally {
    busy = false;
    updateControls();
  }
}

async function move(item, restore) {
  if (busy || !item) return;
  busy = true;
  updateControls();
  const from = restore ? "trash" : "photos", to = restore ? "photos" : "trash";
  try {
    const moved = await request((restore ? "/api/restore/" : "/api/remove/") + item.id, true);
    groups[from] = groups[from].filter(photo => photo.id !== item.id);
    groups[to].push(moved);
    groups[to].sort((a, b) => a.name.localeCompare(b.name, "pl"));
    render(group === to ? items().indexOf(moved) : index);
    if (restore) notify("Przywrócono zdjęcie do input/");
    else notify("Przeniesiono do kosza", () => move(moved, true));
  } catch (error) {
    notify(error.message);
  } finally {
    busy = false;
    updateControls();
  }
}

for (const id of ["photos", "trash"]) {
  $(id).onclick = () => {
    if (group === id || busy) return;
    group = id;
    $("toast").hidden = true;
    render(positions[group]);
  };
}
$("reloadList").onclick = reload;
$("prev").onclick = () => selectPhoto(index - 1);
$("next").onclick = () => selectPhoto(index + 1);
$("zoom").onclick = () => zoom(!canvas.classList.contains("enlarged"));
action.onclick = () => move(current(), group === "trash");
document.addEventListener("keydown", event => {
  if (event.ctrlKey || event.metaKey || event.altKey || busy) return;
  switch (event.key) {
    case "ArrowLeft": $("prev").click(); break;
    case "ArrowRight": $("next").click(); break;
    case "Home": selectPhoto(0); break;
    case "End": selectPhoto(items().length - 1); break;
    case " ": $("zoom").click(); break;
    case "Escape": zoom(false); break;
    case "Delete":
    case "Backspace":
      if (!event.repeat && group === "photos") action.click();
      break;
    default: return;
  }
  event.preventDefault();
});
let wheelTime = 0;
$("stage").addEventListener("wheel", event => {
  if (canvas.classList.contains("enlarged") || event.ctrlKey) return;
  event.preventDefault();
  const delta = Math.abs(event.deltaX) > Math.abs(event.deltaY) ? event.deltaX : event.deltaY;
  if (Math.abs(delta) < 3 || event.timeStamp - wheelTime < 260) return;
  wheelTime = event.timeStamp;
  $(delta > 0 ? "next" : "prev").click();
}, {passive: false});
strip.addEventListener("wheel", event => {
  if (Math.abs(event.deltaY) > Math.abs(event.deltaX)) {
    event.preventDefault();
    strip.scrollLeft += event.deltaY;
  }
}, {passive: false});
reload();
