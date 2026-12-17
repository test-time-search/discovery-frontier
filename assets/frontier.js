const film = document.getElementById("feature-film");
const poster = document.querySelector(".feature-play");
let filmOpener = document.querySelector(".watch-film");
const closeFilm = document.querySelector(".close-film");
const chapterList = document.querySelector(".film-chapters");
const chapters = Array.from(chapterList.querySelectorAll("button"));
const caption = document.getElementById("film-caption");
const diagram = document.getElementById("batch-animation");
const tree = document.getElementById("tree-film");
const videos = [film, diagram, tree];
const languageLink = document.querySelector(".nav-lang");
languageLink.hash = location.hash;

function play(video) {
  video.play().catch(() => {
    // Rapid switching can interrupt play(). Leave the native controls
    // available if the browser requires the visitor to start playback again.
    if (video.paused && (video === film || video.error)) {
      video.controls = true;
      if (video === film) poster.hidden = true;
    }
  });
}

for (const video of videos) {
  video.addEventListener("play", () => {
    for (const other of videos) if (other !== video) other.pause();
  });
}
document.addEventListener("visibilitychange", () => {
  if (document.hidden) videos.forEach(video => video.pause());
});

// A link from the README opens the cover. Start sound only on a direct action.
function playFilm(time) {
  film.controls = true;
  poster.hidden = true;
  if (time !== undefined) {
    // Select a frame just inside the chapter, even when the MP4 timebase rounds down.
    film.currentTime = time ? time + 0.02 : 0;
  }
  play(film);
}

function updateChapter() {
  const time = film.currentTime;
  chapters.forEach((button, index) => {
    const next = chapters[index + 1];
    if (time >= Number(button.dataset.time) && (!next || time < Number(next.dataset.time))) {
      button.setAttribute("aria-current", "true");
    } else {
      button.removeAttribute("aria-current");
    }
  });
}

if (film.canPlayType("video/mp4")) {
  film.controls = false;
  poster.hidden = false;
  chapterList.hidden = false;

  for (const link of document.querySelectorAll('a[aria-controls="film"]')) {
    link.addEventListener("click", event => {
      if (event.ctrlKey || event.metaKey || event.shiftKey || event.altKey || event.button !== 0) return;
      event.preventDefault();
      filmOpener = link;
      if (location.hash === link.hash) {
        document.getElementById("film").scrollIntoView();
      } else {
        location.hash = link.hash;
      }
      playFilm();
      film.focus({preventScroll: true});
    });
  }
  poster.addEventListener("click", () => {
    playFilm();
    film.focus({preventScroll: true});
  });
  for (const button of chapters) {
    button.addEventListener("click", () => playFilm(Number(button.dataset.time)));
  }
  film.addEventListener("play", () => {
    poster.hidden = true;
    film.controls = true;
    updateChapter();
  });
  film.addEventListener("timeupdate", updateChapter);
  film.addEventListener("seeked", updateChapter);
  film.addEventListener("error", () => {
    poster.hidden = true;
    film.controls = true;
  });

  // The English text is part of the picture. Render translated captions
  // below it, and use the native track when only the video is fullscreen.
  const tracks = Array.from(film.textTracks);
  const preferred = (film.querySelector("track[default]") || film.querySelector("track")).track;
  let started = false;
  let usingNative = false;
  function showCaption() {
    const cue = preferred.activeCues?.[0];
    // Keep its height through speech pauses so the chapter controls stay put.
    caption.hidden = !started || preferred.mode !== "hidden" || tracks.some(t => t.mode === "showing");
    caption.textContent = cue ? cue.text.replace(/\n/g, " ") : "";
  }
  film.addEventListener("play", () => {
    if (!started) {
      started = true;
      preferred.mode = "hidden";
    }
    showCaption();
  });
  function fullscreenCaptions(active) {
    if (active && preferred.kind === "subtitles" && !caption.hidden) {
      usingNative = true;
      preferred.mode = "showing";
    } else if (!active && usingNative) {
      if (preferred.mode === "showing") preferred.mode = "hidden";
      usingNative = false;
    }
    showCaption();
  }
  document.addEventListener("fullscreenchange", () => fullscreenCaptions(document.fullscreenElement === film));
  film.addEventListener("webkitbeginfullscreen", () => fullscreenCaptions(true));
  film.addEventListener("webkitendfullscreen", () => fullscreenCaptions(false));
  preferred.addEventListener("cuechange", showCaption);
  film.textTracks.addEventListener("change", showCaption);
  film.addEventListener("ended", showCaption);
}

window.addEventListener("hashchange", () => {
  languageLink.hash = location.hash;
  if (location.hash !== "#film") film.pause();
  else {
    tree.pause();
    diagram.pause();
  }
});
closeFilm.addEventListener("click", () => {
  requestAnimationFrame(() => filmOpener.focus({preventScroll: true}));
});
document.addEventListener("keydown", event => {
  if (event.key === "Escape" && location.hash === "#film" && !document.fullscreenElement) {
    closeFilm.click();
  }
});

function setupAnimation(video) {
  if (!video.canPlayType("video/mp4")) return;
  const actions = video.closest("figure").querySelector(".animation-actions");
  const [toggle, replay] = actions.querySelectorAll("button");
  const label = toggle.querySelector(".toggle-text");
  const playLabel = label.textContent;
  const togglePlay = () => video.paused ? play(video) : video.pause();
  function sync() {
    toggle.classList.toggle("playing", !video.paused);
    label.textContent = video.paused ? playLabel : toggle.dataset.pause;
  }
  video.controls = false;
  actions.hidden = false;
  toggle.addEventListener("click", togglePlay);
  video.addEventListener("click", togglePlay);
  replay.addEventListener("click", () => {
    video.currentTime = 0;
    play(video);
  });
  for (const event of ["play", "pause", "ended"]) video.addEventListener(event, sync);
}
setupAnimation(diagram);
setupAnimation(tree);

const narrow = window.matchMedia("(max-width: 600px)");
const desktopPoster = diagram.poster;
function diagramPoster() {
  diagram.poster = narrow.matches ? diagram.dataset.mobilePoster : desktopPoster;
}
diagramPoster();
narrow.addEventListener("change", () => {
  // Source media is chosen at load time. Retain the paused or playing moment on rotation.
  const time = diagram.currentTime;
  const resume = !diagram.paused;
  diagramPoster();
  if (time || resume) {
    diagram.addEventListener("loadedmetadata", () => {
      diagram.currentTime = Math.min(time, diagram.duration);
      if (resume && !document.hidden && film.paused && tree.paused) play(diagram);
    }, {once: true});
    diagram.preload = "metadata";
  }
  diagram.load();
});

if ("IntersectionObserver" in window) {
  const visibility = new IntersectionObserver(entries => {
    for (const entry of entries) if (!entry.isIntersecting) entry.target.pause();
  });
  visibility.observe(tree);
  visibility.observe(diagram);
}

// Open the method comparison on its printed page when the manuscript is available.
const manuscript = document.getElementById("manuscript-pdf");
if (manuscript) {
  for (const link of document.querySelectorAll("a[data-paper-page]")) {
    const page = new URL(manuscript.href);
    page.hash = `page=${link.dataset.paperPage}`;
    link.href = page.href;
  }
}
