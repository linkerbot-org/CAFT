(() => {
  "use strict";

  const header = document.querySelector("[data-header]");
  const navToggle = document.querySelector(".nav-toggle");
  const siteNav = document.querySelector("#site-nav");

  const updateHeader = () => {
    if (header) header.classList.toggle("is-scrolled", window.scrollY > 12);
  };
  updateHeader();
  window.addEventListener("scroll", updateHeader, { passive: true });

  const closeNav = () => {
    document.body.classList.remove("nav-open");
    navToggle?.setAttribute("aria-expanded", "false");
  };

  navToggle?.addEventListener("click", () => {
    const isOpen = document.body.classList.toggle("nav-open");
    navToggle.setAttribute("aria-expanded", String(isOpen));
  });

  siteNav?.addEventListener("click", (event) => {
    if (event.target.closest("a")) closeNav();
  });

  window.addEventListener("keydown", (event) => {
    if (event.key === "Escape") closeNav();
  });

  const sectionLinks = [...document.querySelectorAll('.site-nav a[href^="#"]')];
  const sections = sectionLinks
    .map((link) => document.querySelector(link.getAttribute("href")))
    .filter(Boolean);

  if ("IntersectionObserver" in window && sections.length) {
    const observer = new IntersectionObserver(
      (entries) => {
        const visible = entries
          .filter((entry) => entry.isIntersecting)
          .sort((a, b) => b.intersectionRatio - a.intersectionRatio)[0];
        if (!visible) return;

        sectionLinks.forEach((link) => {
          link.classList.toggle("is-active", link.getAttribute("href") === `#${visible.target.id}`);
        });
      },
      { rootMargin: "-28% 0px -58% 0px", threshold: [0.12, 0.35, 0.65] }
    );
    sections.forEach((section) => observer.observe(section));
  }

  const activatePanel = (buttons, panels, activeKey, buttonAttr, panelAttr) => {
    buttons.forEach((button) => {
      const active = button.dataset[buttonAttr] === activeKey;
      button.classList.toggle("is-active", active);
      button.setAttribute("aria-selected", String(active));
    });
    panels.forEach((panel) => {
      const active = panel.dataset[panelAttr] === activeKey;
      panel.classList.toggle("is-active", active);
      panel.hidden = !active;
    });
  };

  const sensorButtons = [...document.querySelectorAll("[data-sensor-tab]")];
  const sensorPanels = [...document.querySelectorAll("[data-sensor-panel]")];
  sensorButtons.forEach((button) => {
    button.addEventListener("click", () => {
      activatePanel(sensorButtons, sensorPanels, button.dataset.sensorTab, "sensorTab", "sensorPanel");
    });
  });

  const resultButtons = [...document.querySelectorAll("[data-result-tab]")];
  const resultPanels = [...document.querySelectorAll("[data-result-panel]")];
  resultButtons.forEach((button) => {
    button.addEventListener("click", () => {
      activatePanel(resultButtons, resultPanels, button.dataset.resultTab, "resultTab", "resultPanel");
    });
  });

  const mapConfigs = {
    o6: { cols: 10, rows: 4, phase: 0.4 },
    g20: { cols: 12, rows: 12, phase: 1.3 },
    "univtac-left": { cols: 9, rows: 8, phase: 2.1 },
    "univtac-right": { cols: 9, rows: 8, phase: 2.8 }
  };

  const renderMap = (map, frame = 6) => {
    const key = map.dataset.tactileMap;
    const config = mapConfigs[key];
    if (!config) return;

    const count = config.cols * config.rows;
    const time = frame / 8;
    const cells = Array.from({ length: count }, (_, index) => {
      const col = index % config.cols;
      const row = Math.floor(index / config.cols);
      const cx = (col - (config.cols - 1) / 2) / config.cols;
      const cy = (row - (config.rows - 1) / 2) / config.rows;
      const radius = Math.sqrt(cx * cx + cy * cy);
      const wave = Math.sin((col * 0.8 + row * 1.1) * 0.72 + config.phase + time * 4.6);
      const contact = Math.exp(-radius * 7.5) * (0.52 + 0.38 * Math.sin(time * Math.PI));
      const heat = Math.max(0.03, Math.min(0.98, 0.12 + contact * 0.9 + wave * 0.09));
      return `<span style="--heat:${heat.toFixed(3)}"></span>`;
    }).join("");

    map.innerHTML = cells;
  };

  const maps = [...document.querySelectorAll("[data-tactile-map]")];
  maps.forEach((map) => renderMap(map, 6));

  const frameInputs = [...document.querySelectorAll("[data-frame-input]")];
  frameInputs.forEach((input) => {
    const sensor = input.dataset.frameInput;
    input.addEventListener("input", () => {
      const frame = Number(input.value);
      const output = document.querySelector(`[data-frame-output="${sensor}"]`);
      if (output) output.textContent = `${frame + 1} / 9`;

      maps
        .filter((map) => map.dataset.tactileMap === sensor || (sensor === "univtac" && map.dataset.tactileMap.startsWith("univtac-")))
        .forEach((map) => renderMap(map, frame));
    });
  });

  const dialog = document.querySelector("#image-dialog");
  const dialogImage = document.querySelector("#dialog-image");
  const dialogCaption = document.querySelector("#dialog-caption");

  document.querySelectorAll("[data-zoom-src]").forEach((button) => {
    button.addEventListener("click", () => {
      if (!(dialog instanceof HTMLDialogElement)) return;
      dialogImage.src = button.dataset.zoomSrc || "";
      dialogImage.alt = button.querySelector("img")?.alt || "";
      dialogCaption.textContent = button.dataset.zoomCaption || "";
      dialog.showModal();
    });
  });

  dialog?.addEventListener("click", (event) => {
    if (event.target === dialog) dialog.close();
  });

  const copyButton = document.querySelector("[data-copy-target]");
  copyButton?.addEventListener("click", async () => {
    const target = document.querySelector(`#${copyButton.dataset.copyTarget}`);
    if (!target) return;
    const text = target.textContent;
    const originalLabel = copyButton.textContent;

    try {
      await navigator.clipboard.writeText(text);
      copyButton.textContent = "Copied";
    } catch {
      const range = document.createRange();
      range.selectNodeContents(target);
      const selection = window.getSelection();
      selection?.removeAllRanges();
      selection?.addRange(range);
      copyButton.textContent = "Selected";
    }

    window.setTimeout(() => {
      copyButton.textContent = originalLabel;
    }, 1600);
  });
})();
