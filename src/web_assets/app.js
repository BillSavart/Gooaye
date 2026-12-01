(() => {
  const root = document.documentElement;
  const reduceMotion = window.matchMedia("(prefers-reduced-motion: reduce)");
  const themeBtn = document.getElementById("theme-toggle");
  const themeLabel = themeBtn?.querySelector(".theme-label");
  try {
    const savedTheme = localStorage.getItem("gooaye-theme");
    if (savedTheme === "light" || savedTheme === "dark") root.dataset.theme = savedTheme;
  } catch {
    // Local file previews may block storage.
  }

  function updateThemeLabel() {
    if (themeLabel) themeLabel.textContent = root.dataset.theme === "dark" ? "淺色模式" : "深色模式";
  }

  updateThemeLabel();
  themeBtn?.addEventListener("click", () => {
    root.dataset.theme = root.dataset.theme === "dark" ? "light" : "dark";
    updateThemeLabel();
    try {
      localStorage.setItem("gooaye-theme", root.dataset.theme);
    } catch {
      // The current page can still switch themes without storage.
    }
  });

  const backToTop = document.getElementById("back-to-top");
  if (backToTop) {
    function updateBackToTop() {
      const hidden = window.scrollY < 320;
      if (backToTop.hidden !== hidden) backToTop.hidden = hidden;
    }

    window.addEventListener("scroll", updateBackToTop, { passive: true });
    backToTop.addEventListener("click", () => {
      window.scrollTo({ top: 0, behavior: reduceMotion.matches ? "auto" : "smooth" });
      document.querySelector(".brand")?.focus({ preventScroll: true });
    });
    updateBackToTop();
  }

  function escHtml(s) {
    return String(s || "").replace(/[&<>"]/g, (c) => (
      { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]
    ));
  }

  function escapeRegex(s) {
    return s.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
  }

  // Safely highlight raw text BEFORE HTML escaping so entities like &amp; are never corrupted.
  function highlightTerms(rawText, terms) {
    if (!terms || !terms.length) return escHtml(rawText);
    const pattern = terms.map(escapeRegex).filter(Boolean).join("|");
    if (!pattern) return escHtml(rawText);
    const re = new RegExp(pattern, "gi");
    let out = "";
    let lastIdx = 0;
    let match;
    while ((match = re.exec(rawText)) !== null) {
      if (match.index > lastIdx) {
        out += escHtml(rawText.slice(lastIdx, match.index));
      }
      out += `<mark>${escHtml(match[0])}</mark>`;
      lastIdx = re.lastIndex;
      if (match[0].length === 0) re.lastIndex += 1;
    }
    if (lastIdx < rawText.length) {
      out += escHtml(rawText.slice(lastIdx));
    }
    return out;
  }

  function formatSec(sec) {
    const s = Math.max(0, Math.floor(sec));
    const m = Math.floor(s / 60);
    const r = s % 60;
    return `${String(m).padStart(2, "0")}:${String(r).padStart(2, "0")}`;
  }

  function parseTerms(q) {
    return q.trim().split(/\s+/).map((t) => t.trim()).filter(Boolean);
  }

  function activateTab(target) {
    document.querySelectorAll(".tab-btn").forEach((b) => {
      const selected = b.dataset.tab === target;
      b.classList.toggle("active", selected);
      b.setAttribute("aria-pressed", String(selected));
    });
    document.querySelectorAll(".tab-panel").forEach((p) => {
      p.classList.toggle("active", p.id === `tab-${target}`);
    });
  }

  function jumpToTranscriptSec(targetSec) {
    if (!Number.isFinite(targetSec) || targetSec < 0) return;
    activateTab("transcript");
    const paras = Array.from(document.querySelectorAll(".tx-para"));
    let bestPara = null;
    let bestDiff = Infinity;
    paras.forEach((p) => {
      p.classList.remove("target-highlight");
      if (p.classList.contains("hidden")) return;
      const pSec = parseInt(p.dataset.sec || "0", 10);
      const diff = Math.abs(pSec - targetSec);
      if (diff < bestDiff) {
        bestDiff = diff;
        bestPara = p;
      }
    });
    if (bestPara) {
      bestPara.classList.add("target-highlight");
      bestPara.scrollIntoView({ behavior: reduceMotion.matches ? "auto" : "smooth", block: "center" });
    }
  }

  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => activateTab(btn.dataset.tab));
  });

  document.addEventListener("click", (e) => {
    const tabBtn = e.target.closest("[data-switch-tab]");
    if (tabBtn) {
      activateTab(tabBtn.dataset.switchTab);
      return;
    }
    const tsBtn = e.target.closest("[data-jump-sec]");
    if (tsBtn) {
      const sec = parseInt(tsBtn.dataset.jumpSec || "0", 10);
      jumpToTranscriptSec(sec);
    }
  });

  const outline = document.querySelector(".report-outline");
  const reportHeadings = document.querySelectorAll(".report-body h2");
  if (outline && reportHeadings.length) {
    const list = outline.querySelector("ul");
    reportHeadings.forEach((heading, index) => {
      heading.id = `report-section-${index + 1}`;
      const entry = document.createElement("li");
      const link = document.createElement("a");
      link.href = `#${heading.id}`;
      link.textContent = heading.textContent.replace(/^\d+\.\s*/, "");
      entry.append(link);
      list.append(entry);
    });
    outline.hidden = false;
    outline.parentElement.classList.add("has-outline");
  }

  // Episode page: in-page transcript filter + deep-link (?t=sec&q=query)
  const txSearch = document.getElementById("tx-search");
  const txCount = document.getElementById("tx-match-count");
  if (txSearch) {
    const paras = Array.from(document.querySelectorAll(".tx-para"));
    paras.forEach((p) => {
      const span = p.querySelector(".tx-text");
      if (span) span.dataset.raw = span.textContent || "";
    });

    function runTxFilter() {
      const terms = parseTerms(txSearch.value);
      const termsLower = terms.map((t) => t.toLowerCase());
      let hits = 0;
      paras.forEach((p) => {
        const span = p.querySelector(".tx-text");
        if (!span) return;
        const raw = span.dataset.raw || "";
        if (!terms.length) {
          p.classList.remove("hidden");
          span.textContent = raw;
          return;
        }
        const rawLower = raw.toLowerCase();
        const matched = termsLower.every((t) => rawLower.includes(t));
        if (!matched) {
          p.classList.add("hidden");
          span.textContent = raw;
        } else {
          p.classList.remove("hidden");
          hits += 1;
          span.innerHTML = highlightTerms(raw, terms);
        }
      });
      if (txCount) txCount.textContent = terms.length ? `符合 ${hits} 個段落` : "";
    }

    txSearch.addEventListener("input", runTxFilter);

    // Handle deep link from global full-text search
    const params = new URLSearchParams(window.location.search);
    const qParam = params.get("q");
    const tParam = params.get("t");
    if (qParam || tParam !== null) {
      activateTab("transcript");
      if (qParam) {
        txSearch.value = qParam;
        runTxFilter();
      }
      if (tParam !== null) {
        const targetSec = parseInt(tParam, 10);
        if (Number.isFinite(targetSec) && targetSec >= 0) {
          jumpToTranscriptSec(targetSec);
        }
      }
    }
  }

  // Index page: live filtering, pagination, and lazy year-chunk full-text search
  const grid = document.getElementById("episodes-grid");
  if (grid && window.__EP_INDEX__) {
    const allItems = window.__EP_INDEX__.filter((item) => item.has_transcript);
    const chunkFiles = window.__FT_CHUNKS__ || {};
    window.__FT_DATA__ = window.__FT_DATA__ || {};
    const chunkStates = new Map();
    const fulltextHits = new Map();
    let lastQuery = "";

    const searchInput = document.getElementById("global-search");
    const yearFilter = document.getElementById("year-filter");
    const sortSelect = document.getElementById("sort-order");
    const resultInfo = document.getElementById("result-info");
    const searchHint = document.getElementById("search-hint");
    const idleSearchHint = searchHint?.textContent || "";
    const retrySearch = document.getElementById("retry-search");
    const listEnd = document.getElementById("list-end");
    const PAGE_SIZE = 48;
    let visibleLimit = PAGE_SIZE;
    let activeTag = "";
    let debounceTimer = null;
    let appendNextBatch = null;
    const listObserver = listEnd && typeof IntersectionObserver === "function"
      ? new IntersectionObserver((entries) => {
          if (entries.some((entry) => entry.isIntersecting)) appendNextBatch?.();
        }, { rootMargin: "0px 0px 320px" })
      : null;

    function loadChunk(yearKey, retry = false) {
      chunkStates.set(yearKey, "loading");
      const url = new URL(chunkFiles[yearKey], document.baseURI);
      if (retry) url.searchParams.set("retry", Date.now().toString());
      const script = document.createElement("script");
      script.src = url.href;
      script.async = true;

      function settleChunk(state) {
        chunkStates.set(yearKey, state);
        script.remove();
        const selectedYear = yearFilter?.value || "all";
        if (debounceTimer === null && searchInput?.value.trim() &&
            (selectedYear === "all" || selectedYear === yearKey)) {
          render();
        }
      }

      script.onload = () => {
        const hasEntries = allItems.some((item) =>
          item.year === yearKey && Array.isArray(window.__FT_DATA__[item.slug])
        );
        settleChunk(hasEntries ? "loaded" : "failed");
      };
      script.onerror = () => settleChunk("failed");
      document.body.appendChild(script);
    }

    function makeSnippet(text, terms) {
      const lower = text.toLowerCase();
      let firstPos = -1;
      for (const t of terms) {
        const idx = lower.indexOf(t.toLowerCase());
        if (idx !== -1 && (firstPos === -1 || idx < firstPos)) firstPos = idx;
      }
      const start = Math.max(0, firstPos - 28);
      const end = Math.min(text.length, start + 118);
      const prefix = start > 0 ? "…" : "";
      const suffix = end < text.length ? "…" : "";
      return prefix + highlightTerms(text.slice(start, end), terms) + suffix;
    }

    function findFulltextHits(entries, termsLower) {
      const hits = [];

      // First try paragraph-level AND matches (most precise)
      for (let i = 0; i < entries.length; i++) {
        const [sec, txt] = entries[i];
        const low = txt.toLowerCase();
        if (termsLower.every((t) => low.includes(t))) {
          hits.push({ sec, txt });
          if (hits.length >= 3) break;
        }
      }
      if (hits.length > 0) return hits;

      // Fallback: episode-level AND across different paragraphs
      if (termsLower.length > 1) {
        const found = new Set();
        const candidateHits = [];
        for (let i = 0; i < entries.length; i++) {
          const [sec, txt] = entries[i];
          const low = txt.toLowerCase();
          let hitHere = false;
          for (const t of termsLower) {
            if (low.includes(t)) {
              found.add(t);
              hitHere = true;
            }
          }
          if (hitHere && candidateHits.length < 3) {
            candidateHits.push({ sec, txt });
          }
        }
        if (found.size === termsLower.length) return candidateHits;
      }
      return [];
    }

    document.querySelectorAll(".filter-chip").forEach((chip) => {
      chip.addEventListener("click", () => {
        activeTag = chip.dataset.tag || "";
        visibleLimit = PAGE_SIZE;
        document.querySelectorAll(".filter-chip").forEach((c) => {
          c.classList.toggle("active", c === chip);
          c.setAttribute("aria-pressed", String(c === chip));
        });
        render();
      });
    });

    function render() {
      const rawQ = (searchInput?.value || "").trim();
      const terms = parseTerms(rawQ);
      const searching = terms.length > 0;
      const termsLower = [...new Set(terms.map((t) => t.toLowerCase()))];
      const year = yearFilter?.value || "all";
      const sortOrder = sortSelect?.value || "desc";

      if (rawQ !== lastQuery) {
        fulltextHits.clear();
        lastQuery = rawQ;
      }
      const targetYears = searching ? Object.keys(chunkFiles).filter((y) => year === "all" || y === year) : [];
      for (const yearKey of targetYears) {
        if (!chunkStates.has(yearKey)) loadChunk(yearKey);
      }
      const loadedCount = targetYears.filter((y) => chunkStates.get(y) === "loaded").length;
      const pending = targetYears.some((y) => chunkStates.get(y) === "loading");
      const failed = targetYears.some((y) => chunkStates.get(y) === "failed");
      const incomplete = pending || failed;

      // Match the full catalogue before applying the card display limit.
      const matchedRecords = [];
      for (const item of allItems) {
        if (year !== "all" && item.year !== year) continue;
        if (activeTag && !(item.tags || []).includes(activeTag)) continue;

        let ftHits = [];
        if (searching) {
          const entries = window.__FT_DATA__[item.slug];
          if (!fulltextHits.has(item.slug) && Array.isArray(entries)) {
            fulltextHits.set(item.slug, findFulltextHits(entries, termsLower));
          }
          ftHits = fulltextHits.get(item.slug) || [];
          if (!ftHits.length) {
            const metaHay = `${item.title} ${item.published} ${item.summary} ${(item.tags || []).join(" ")} ${item.search_text}`.toLowerCase();
            if (!termsLower.every((t) => metaHay.includes(t))) continue;
          }
        }
        matchedRecords.push({ item, ftHits });
      }

      matchedRecords.sort((a, b) => {
        const na = a.item.ep_num ?? -1;
        const nb = b.item.ep_num ?? -1;
        return sortOrder === "asc" ? na - nb : nb - na;
      });

      if (resultInfo) {
        let status = "";
        if (searching) {
          const count = matchedRecords.length.toLocaleString("zh-TW");
          if (matchedRecords.length || !incomplete) {
            status = `${incomplete ? "目前" : ""}找到 ${count} 集`;
          } else {
            status = pending ? "搜尋中…" : "全文搜尋未完成";
          }
        }
        if (resultInfo.textContent !== status) resultInfo.textContent = status;
      }
      if (searchHint) {
        let hint = idleSearchHint;
        if (pending) hint = `正在載入全文索引（${loadedCount} / ${targetYears.length}）…`;
        else if (failed) hint = "部分全文索引載入失敗，搜尋結果可能不完整。";
        if (searchHint.textContent !== hint) searchHint.textContent = hint;
      }
      if (retrySearch) retrySearch.hidden = !failed;

      let displayed = listObserver ? Math.min(visibleLimit, matchedRecords.length) : matchedRecords.length;
      grid.classList.toggle("is-searching", searching);
      const renderCard = ({ item, ftHits }) => {
        const badge = item.has_report
          ? '<span class="badge badge-report">分析報告</span>'
          : '<span class="badge badge-tx">逐字稿</span>';
        const tagsHtml = (item.tags || []).slice(0, 3).map((t) => `<span class="tag">${escHtml(t)}</span>`).join("");
        const epHref = `episodes/${encodeURIComponent(item.slug)}.html`;
        const title = highlightTerms(item.title, terms);
        const titleHtml = `<a href="${epHref}"><span>${title}</span><span class="card-arrow" aria-hidden="true">↗</span></a>`;

        let hitsHtml = "";
        if (ftHits.length) {
          const rows = ftHits.map((h) => {
            const isReport = h.sec < 0;
            const hitTerms = terms.filter((term) => h.txt.toLowerCase().includes(term.toLowerCase()));
            const jumpHref = isReport
              ? `${epHref}`
              : `${epHref}?t=${h.sec}&q=${encodeURIComponent(hitTerms.join(" "))}`;
            const badgeText = isReport ? "報告" : formatSec(h.sec);
            return (
              `<div class="hit-item">` +
              `<a class="hit-link" href="${jumpHref}">${badgeText}</a>` +
              `${makeSnippet(h.txt, terms)}` +
              `</div>`
            );
          }).join("");
          hitsHtml = `<div class="hit-list">${rows}</div>`;
        }

        return `
          <article class="ep-card">
            <div class="ep-card-top">
              <span><time datetime="${escHtml(item.published)}">${escHtml(item.published)}</time> · ${escHtml(item.duration)}</span>
              ${badge}
            </div>
            <h3 class="ep-title">${titleHtml}</h3>
            ${item.summary ? `<p class="ep-summary">${highlightTerms(item.summary, terms)}</p>` : ""}
            ${hitsHtml}
            <div class="tag-row">${tagsHtml}</div>
          </article>
        `;
      };
      let emptyMessage = "找不到符合條件的集數。";
      if (pending) emptyMessage = "正在搜尋逐字稿與報告…";
      else if (failed) emptyMessage = "全文搜尋未完成，請重試載入索引。";
      grid.innerHTML = matchedRecords.slice(0, displayed).map(renderCard).join("")
        || `<p class="empty-results">${emptyMessage}</p>`;

      if (listObserver) {
        function watchListEnd() {
          listObserver.unobserve(listEnd);
          listObserver.takeRecords();
          listEnd.hidden = displayed >= matchedRecords.length;
          if (!listEnd.hidden) listObserver.observe(listEnd);
        }

        appendNextBatch = () => {
          const next = matchedRecords.slice(displayed, displayed + PAGE_SIZE);
          if (!next.length) return;
          grid.insertAdjacentHTML("beforeend", next.map(renderCard).join(""));
          displayed += next.length;
          visibleLimit = displayed;
          watchListEnd();
        };
        watchListEnd();
      }
    }

    if (searchInput) {
      searchInput.addEventListener("input", () => {
        appendNextBatch = null;
        visibleLimit = PAGE_SIZE;
        clearTimeout(debounceTimer);
        debounceTimer = setTimeout(() => {
          debounceTimer = null;
          render();
        }, 150);
      });
    }
    retrySearch?.addEventListener("click", () => {
      const year = yearFilter?.value || "all";
      for (const [yearKey, state] of chunkStates) {
        if (state === "failed" && (year === "all" || yearKey === year)) loadChunk(yearKey, true);
      }
      render();
    });
    [yearFilter, sortSelect].forEach((el) => {
      if (el) {
        el.addEventListener("change", () => {
          visibleLimit = PAGE_SIZE;
          render();
        });
      }
    });
    render();
  }
})();
