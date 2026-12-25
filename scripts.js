/**
 * Khoidoo Academic Homepage - Advanced Interactivity & Filtering Suite
 * Features:
 * - Smooth anchor scrolling & ScrollSpy navigation
 * - News items toggle / progressive disclosure
 * - Expandable BibTeX drawers with instant clipboard copy
 * - Scalable Publication Filtering (Topic, Year & Keyword Search)
 * - Scalable Project Filtering (Topic Tabs)
 * - Floating Back-to-Top button with scroll observer
 */

// Smooth scrolling for all internal anchors
function initSmoothScroll() {
  document.querySelectorAll('a[href^="#"]').forEach(a => {
    a.addEventListener('click', e => {
      const href = a.getAttribute('href');
      if (href && href.length > 1) {
        const targetEl = document.querySelector(href);
        if (targetEl) {
          e.preventDefault();
          targetEl.scrollIntoView({ behavior: 'smooth', block: 'start' });
        }
      }
    });
  });
}

// ScrollSpy to highlight active navigation link
function initScrollSpy() {
  const navPills = document.querySelectorAll('.quick-nav .nav-pill');
  const sections = document.querySelectorAll('main.content section[id]');
  if (!navPills.length || !sections.length) return;

  const observerOptions = {
    root: null,
    rootMargin: '-20% 0px -70% 0px',
    threshold: 0
  };

  const observer = new IntersectionObserver((entries) => {
    entries.forEach(entry => {
      if (entry.isIntersecting) {
        const id = entry.target.getAttribute('id');
        navPills.forEach(pill => {
          if (pill.getAttribute('href') === `#${id}`) {
            pill.classList.add('active');
          } else {
            pill.classList.remove('active');
          }
        });
      }
    });
  }, observerOptions);

  sections.forEach(section => observer.observe(section));
}

// News toggle controller (collapses items beyond N)
function initNewsToggle() {
  const N = 10; // number of news items to show initially
  const newsList = document.querySelector('.news-list');
  const toggleWrap = document.querySelector('.news-toggle-wrap');
  const toggleBtn = document.querySelector('.more-news-btn');
  
  if (!newsList) return;

  const newsItems = Array.from(newsList.querySelectorAll('.news-item'));
  if (newsItems.length <= N) {
    if (toggleWrap) toggleWrap.style.display = 'none';
    return;
  }

  // Hide trailing items
  const hiddenItems = newsItems.slice(N);
  hiddenItems.forEach(item => {
    item.style.display = 'none';
  });

  if (toggleBtn) {
    let expanded = false;
    toggleBtn.addEventListener('click', e => {
      e.preventDefault();
      expanded = !expanded;
      
      hiddenItems.forEach(item => {
        item.style.display = expanded ? '' : 'none';
      });

      toggleBtn.innerHTML = expanded ? 'Show Less &uarr;' : 'More News &rarr;';
      toggleBtn.setAttribute('aria-expanded', String(expanded));

      if (expanded && hiddenItems[0]) {
        hiddenItems[0].scrollIntoView({ behavior: 'smooth', block: 'nearest' });
      }
    });
  }
}

// Publication Filtering & Live Search Engine
function initPubFilters() {
  const pubCards = document.querySelectorAll('.pub-card');
  const topicFilterBtns = document.querySelectorAll('#pub-topic-filters .filter-btn');
  const yearFilterBtns = document.querySelectorAll('#pub-year-filters .filter-btn');
  const searchInput = document.getElementById('pub-search-input');
  const noResultsMsg = document.getElementById('pub-no-results');

  if (!pubCards.length) return;

  let currentTopic = 'all';
  let currentYear = 'all';
  let currentSearch = '';

  function applyFilters() {
    let visibleCount = 0;
    const query = currentSearch.toLowerCase().trim();

    pubCards.forEach(card => {
      const topic = card.getAttribute('data-topic') || '';
      const year = card.getAttribute('data-year') || '';
      const content = card.textContent.toLowerCase();

      const matchesTopic = (currentTopic === 'all') || topic.includes(currentTopic);
      const matchesYear = (currentYear === 'all') || (year === currentYear);
      const matchesSearch = !query || content.includes(query);

      if (matchesTopic && matchesYear && matchesSearch) {
        card.classList.remove('is-hidden');
        visibleCount++;
      } else {
        card.classList.add('is-hidden');
      }
    });

    if (noResultsMsg) {
      noResultsMsg.style.display = visibleCount === 0 ? 'block' : 'none';
    }
  }

  // Topic filter events
  topicFilterBtns.forEach(btn => {
    btn.addEventListener('click', () => {
      topicFilterBtns.forEach(b => b.classList.remove('active'));
      btn.classList.add('active');
      currentTopic = btn.getAttribute('data-filter') || 'all';
      applyFilters();
    });
  });

  // Year filter events
  yearFilterBtns.forEach(btn => {
    btn.addEventListener('click', () => {
      yearFilterBtns.forEach(b => b.classList.remove('active'));
      btn.classList.add('active');
      currentYear = btn.getAttribute('data-filter') || 'all';
      applyFilters();
    });
  });

  // Live search events
  if (searchInput) {
    searchInput.addEventListener('input', (e) => {
      currentSearch = e.target.value;
      applyFilters();
    });
  }
}

// Project Filtering Engine
function initProjectFilters() {
  const projectCards = document.querySelectorAll('.project-card');
  const filterBtns = document.querySelectorAll('#project-filters .filter-btn');

  if (!projectCards.length || !filterBtns.length) return;

  filterBtns.forEach(btn => {
    btn.addEventListener('click', () => {
      filterBtns.forEach(b => b.classList.remove('active'));
      btn.classList.add('active');
      const targetTopic = btn.getAttribute('data-filter') || 'all';

      projectCards.forEach(card => {
        const topic = card.getAttribute('data-topic') || '';
        if (targetTopic === 'all' || topic.includes(targetTopic)) {
          card.classList.remove('is-hidden');
        } else {
          card.classList.add('is-hidden');
        }
      });
    });
  });
}

// BibTeX drawer toggle and clipboard copy handler
function initBibtex() {
  // Toggle drawers
  document.querySelectorAll('.bibtex-trigger').forEach(btn => {
    btn.addEventListener('click', e => {
      e.preventDefault();
      const targetId = btn.getAttribute('data-target');
      if (!targetId) return;
      const drawer = document.getElementById(targetId);
      if (drawer) {
        const isCurrentlyActive = drawer.classList.contains('active');
        drawer.classList.toggle('active');
        btn.setAttribute('aria-expanded', String(!isCurrentlyActive));
      }
    });
  });

  // Copy to clipboard
  document.querySelectorAll('.copy-bibtex-btn').forEach(btn => {
    btn.addEventListener('click', e => {
      e.preventDefault();
      const rawBibtex = btn.getAttribute('data-bibtex');
      if (!rawBibtex) {
        const parent = btn.closest('.bibtex-drawer');
        const codeEl = parent ? parent.querySelector('.bibtex-code') : null;
        if (codeEl) {
          copyTextToClipboard(codeEl.textContent.trim(), btn);
        }
        return;
      }
      copyTextToClipboard(rawBibtex.trim(), btn);
    });
  });
}

function copyTextToClipboard(text, btnElement) {
  if (navigator.clipboard && window.isSecureContext) {
    navigator.clipboard.writeText(text).then(() => {
      showCopySuccess(btnElement);
    }).catch(() => {
      fallbackCopy(text, btnElement);
    });
  } else {
    fallbackCopy(text, btnElement);
  }
}

function fallbackCopy(text, btnElement) {
  const textArea = document.createElement('textarea');
  textArea.value = text;
  textArea.style.position = 'fixed';
  textArea.style.left = '-999999px';
  textArea.style.top = '-999999px';
  document.body.appendChild(textArea);
  textArea.focus();
  textArea.select();
  try {
    document.execCommand('copy');
    showCopySuccess(btnElement);
  } catch (err) {
    console.error('Copy failed:', err);
  }
  document.body.removeChild(textArea);
}

function showCopySuccess(btn) {
  if (!btn) return;
  const originalText = btn.innerHTML;
  btn.innerHTML = 'Copied! &#10003;';
  btn.classList.add('copied');
  setTimeout(() => {
    btn.innerHTML = originalText;
    btn.classList.remove('copied');
  }, 2000);
}

// Back-to-top floating button controller
function initBackToTop() {
  const backToTopBtn = document.getElementById('backToTop');
  if (!backToTopBtn) return;

  window.addEventListener('scroll', () => {
    if (window.scrollY > 300) {
      backToTopBtn.classList.add('show');
    } else {
      backToTopBtn.classList.remove('show');
    }
  }, { passive: true });

  backToTopBtn.addEventListener('click', () => {
    window.scrollTo({ top: 0, behavior: 'smooth' });
  });
}

// ==========================================================================
// Certifications Browser (Static Snapshot + Live Google Sheet Background Sync)
// ==========================================================================
const CERT_SHEET_CSV_URL =
  'https://docs.google.com/spreadsheets/d/1OktCxjirJzocIzgYcUdJ9IU-wzLEkGhsX34eUmN9_kk/gviz/tq?tqx=out:csv&sheet=Database';
const CERT_PAGE_SIZE = 12;
const CERT_PINNED_SUBCATEGORY = 'Generative Deep Learning';
const CERT_CATEGORY_MAP = {
  Schoolarship: 'Scholarship',
  Voluteer: 'Volunteer'
};
const CERT_SUBCATEGORY_MAP = {
  'Data Manipulating': 'Data Manipulation'
};

function isPinnedCert(item) {
  return Boolean(item && item.subCategory === CERT_PINNED_SUBCATEGORY);
}

function sortCertifications(items) {
  const pinned = [];
  const regular = [];
  items.forEach(item => {
    if (isPinnedCert(item)) pinned.push(item);
    else regular.push(item);
  });
  return pinned.concat(regular);
}

function cleanCertText(val) {
  return String(val || '').replace(/\s+/g, ' ').trim();
}

// RFC-4180 CSV parser handling quoted commas, escaped quotes, and multiline cells
function parseCsv(text) {
  const rows = [];
  let row = [];
  let field = '';
  let inQuotes = false;

  for (let i = 0; i < text.length; i++) {
    const ch = text[i];

    if (inQuotes) {
      if (ch === '"') {
        if (text[i + 1] === '"') {
          field += '"';
          i++;
        } else {
          inQuotes = false;
        }
      } else {
        field += ch;
      }
      continue;
    }

    if (ch === '"') {
      inQuotes = true;
    } else if (ch === ',') {
      row.push(field);
      field = '';
    } else if (ch === '\r') {
      if (text[i + 1] === '\n') i++;
      row.push(field);
      rows.push(row);
      row = [];
      field = '';
    } else if (ch === '\n') {
      row.push(field);
      rows.push(row);
      row = [];
      field = '';
    } else {
      field += ch;
    }
  }

  if (field.length > 0 || row.length > 0) {
    row.push(field);
    rows.push(row);
  }

  return rows;
}

function normalizeCertRow(raw) {
  const name = cleanCertText(raw.name);
  const url = cleanCertText(raw.url);
  if (!name || !/^https?:\/\//i.test(url)) return null;

  const organization = cleanCertText(raw.organization);
  const rawCategory = cleanCertText(raw.category);
  const rawSubCategory = cleanCertText(raw.subCategory);

  return {
    name,
    organization,
    category: CERT_CATEGORY_MAP[rawCategory] || rawCategory,
    subCategory: CERT_SUBCATEGORY_MAP[rawSubCategory] || rawSubCategory,
    url
  };
}

function parseCertSheetCsv(csvText) {
  const rows = parseCsv(csvText);
  if (!rows.length) return [];

  const headerIndex = {};
  rows[0].forEach((col, idx) => {
    const key = cleanCertText(col).toUpperCase();
    if (key && !(key in headerIndex)) {
      headerIndex[key] = idx;
    }
  });

  const requiredCols = ['NAME', 'ORGANIZATION', 'CATEGORY', 'SUB-CATEGORY', 'EXTRACTED LINK'];
  if (requiredCols.some(col => !(col in headerIndex))) return [];

  const items = [];
  for (let r = 1; r < rows.length; r++) {
    const cols = rows[r];
    const item = normalizeCertRow({
      name: cols[headerIndex['NAME']],
      organization: cols[headerIndex['ORGANIZATION']],
      category: cols[headerIndex['CATEGORY']],
      subCategory: cols[headerIndex['SUB-CATEGORY']],
      url: cols[headerIndex['EXTRACTED LINK']]
    });
    if (item) items.push(item);
  }

  return items;
}

function countByField(items, field) {
  const counts = new Map();
  items.forEach(item => {
    const val = item[field];
    if (!val) return;
    counts.set(val, (counts.get(val) || 0) + 1);
  });
  return Array.from(counts.entries()).sort((a, b) => b[1] - a[1] || a[0].localeCompare(b[0]));
}

function createExternalLinkSvg() {
  const svgNS = 'http://www.w3.org/2000/svg';
  const svg = document.createElementNS(svgNS, 'svg');
  svg.setAttribute('viewBox', '0 0 24 24');
  svg.setAttribute('aria-hidden', 'true');
  const path = document.createElementNS(svgNS, 'path');
  path.setAttribute(
    'd',
    'M19 19H5V5h7V3H5a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h14a2 2 0 0 0 2-2v-7h-2v7zM14 3v2h3.59l-9.83 9.83 1.41 1.41L19 6.41V10h2V3h-7z'
  );
  svg.appendChild(path);
  return svg;
}

function initCertifications() {
  const sectionEl = document.getElementById('certifications');
  const gridEl = document.getElementById('certs-grid');
  const summaryEl = document.getElementById('cert-count-summary');
  const catTabsEl = document.getElementById('cert-category-filters');
  const orgSelect = document.getElementById('cert-org-select');
  const subCatSelect = document.getElementById('cert-subcat-select');
  const resetBtn = document.getElementById('cert-reset-btn');
  const searchInput = document.getElementById('cert-search-input');
  const noResultsEl = document.getElementById('cert-no-results');
  const footerEl = document.getElementById('certs-footer');
  const showingTextEl = document.getElementById('certs-showing-text');
  const showMoreBtn = document.getElementById('cert-show-more-btn');
  const showAllBtn = document.getElementById('cert-show-all-btn');
  const showLessBtn = document.getElementById('cert-show-less-btn');

  if (!gridEl) return;

  const state = {
    items: sortCertifications(Array.isArray(window.CERTIFICATIONS_DATA) ? window.CERTIFICATIONS_DATA : []),
    category: 'all',
    organization: 'all',
    subCategory: 'all',
    search: '',
    visibleCount: CERT_PAGE_SIZE
  };

  function getFilteredItems() {
    const query = state.search.toLowerCase().trim();
    return state.items.filter(item => {
      if (state.category !== 'all' && item.category !== state.category) return false;
      if (state.organization !== 'all' && item.organization !== state.organization) return false;
      if (state.subCategory !== 'all' && item.subCategory !== state.subCategory) return false;
      if (query) {
        return (
          item.name.toLowerCase().includes(query) ||
          item.organization.toLowerCase().includes(query) ||
          item.category.toLowerCase().includes(query) ||
          item.subCategory.toLowerCase().includes(query)
        );
      }
      return true;
    });
  }

  function buildCategoryPills() {
    if (!catTabsEl) return;
    const entries = countByField(state.items, 'category');
    if (state.category !== 'all' && !entries.some(([cat]) => cat === state.category)) {
      state.category = 'all';
    }

    const frag = document.createDocumentFragment();
    const allEntries = [['all', state.items.length]].concat(entries);

    allEntries.forEach(([value, count]) => {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'filter-btn' + (state.category === value ? ' active' : '');
      btn.setAttribute('data-filter', value);

      const labelText = document.createTextNode(value === 'all' ? 'All' : value);
      const countSpan = document.createElement('span');
      countSpan.className = 'cert-pill-count';
      countSpan.textContent = `(${count})`;

      btn.appendChild(labelText);
      btn.appendChild(countSpan);

      btn.addEventListener('click', () => {
        state.category = value;
        catTabsEl.querySelectorAll('.filter-btn').forEach(b => {
          b.classList.toggle('active', b.getAttribute('data-filter') === value);
        });
        rebuildSubCategorySelect();
        state.visibleCount = CERT_PAGE_SIZE;
        render();
      });

      frag.appendChild(btn);
    });

    catTabsEl.innerHTML = '';
    catTabsEl.appendChild(frag);
  }

  function buildOrgSelect() {
    if (!orgSelect) return;
    const entries = countByField(state.items, 'organization');
    if (state.organization !== 'all' && !entries.some(([org]) => org === state.organization)) {
      state.organization = 'all';
    }

    const frag = document.createDocumentFragment();
    const allOpt = document.createElement('option');
    allOpt.value = 'all';
    allOpt.textContent = `All Organizations (${state.items.length})`;
    frag.appendChild(allOpt);

    entries.forEach(([org, count]) => {
      const opt = document.createElement('option');
      opt.value = org;
      opt.textContent = `${org} (${count})`;
      frag.appendChild(opt);
    });

    orgSelect.innerHTML = '';
    orgSelect.appendChild(frag);
    orgSelect.value = state.organization;
  }

  function rebuildSubCategorySelect() {
    if (!subCatSelect) return;
    const scopedItems =
      state.category === 'all'
        ? state.items
        : state.items.filter(item => item.category === state.category);
    const entries = countByField(scopedItems, 'subCategory');

    subCatSelect.innerHTML = '';

    if (entries.length === 0) {
      const emptyOpt = document.createElement('option');
      emptyOpt.value = 'all';
      emptyOpt.textContent = 'No sub-categories';
      subCatSelect.appendChild(emptyOpt);
      subCatSelect.disabled = true;
      state.subCategory = 'all';
      subCatSelect.value = 'all';
      return;
    }

    subCatSelect.disabled = false;
    if (state.subCategory !== 'all' && !entries.some(([sub]) => sub === state.subCategory)) {
      state.subCategory = 'all';
    }

    const frag = document.createDocumentFragment();
    const allOpt = document.createElement('option');
    allOpt.value = 'all';
    allOpt.textContent = 'All Sub-categories';
    frag.appendChild(allOpt);

    entries.forEach(([sub, count]) => {
      const opt = document.createElement('option');
      opt.value = sub;
      opt.textContent = `${sub} (${count})`;
      frag.appendChild(opt);
    });

    subCatSelect.appendChild(frag);
    subCatSelect.value = state.subCategory;
  }

  function createCertCard(item) {
    const pinned = isPinnedCert(item);
    const card = document.createElement('article');
    card.className = pinned ? 'cert-card cert-card-pinned' : 'cert-card';

    const topRow = document.createElement('div');
    topRow.className = 'cert-card-top';

    const badgesWrap = document.createElement('div');
    badgesWrap.className = 'cert-card-badges';

    const orgSpan = document.createElement('span');
    orgSpan.className = 'cert-org';
    orgSpan.textContent = item.organization;
    orgSpan.title = item.organization;
    badgesWrap.appendChild(orgSpan);

    if (pinned) {
      const pinBadge = document.createElement('span');
      pinBadge.className = 'cert-pinned-badge';
      pinBadge.textContent = 'Pinned';
      badgesWrap.appendChild(pinBadge);
    }

    const certLink = document.createElement('a');
    certLink.className = 'action-chip cert-link';
    certLink.href = item.url;
    certLink.target = '_blank';
    certLink.rel = 'noopener';
    certLink.appendChild(createExternalLinkSvg());
    certLink.appendChild(document.createTextNode('Certificate'));

    topRow.appendChild(badgesWrap);
    topRow.appendChild(certLink);

    const titleEl = document.createElement('h3');
    titleEl.className = 'cert-name';
    const titleLink = document.createElement('a');
    titleLink.href = item.url;
    titleLink.target = '_blank';
    titleLink.rel = 'noopener';
    titleLink.textContent = item.name;
    titleEl.appendChild(titleLink);

    const tagsEl = document.createElement('div');
    tagsEl.className = 'cert-tags';

    const catBadge = document.createElement('span');
    catBadge.className = 'cert-badge-cat';
    catBadge.textContent = item.category;
    tagsEl.appendChild(catBadge);

    if (item.subCategory) {
      const subBadge = document.createElement('span');
      subBadge.className = 'cert-badge-subcat';
      subBadge.textContent = item.subCategory;
      tagsEl.appendChild(subBadge);
    }

    card.appendChild(topRow);
    card.appendChild(titleEl);
    card.appendChild(tagsEl);
    return card;
  }

  function render() {
    const filtered = getFilteredItems();
    const total = state.items.length;
    const matchCount = filtered.length;
    const shown = Math.min(state.visibleCount, matchCount);

    const frag = document.createDocumentFragment();
    for (let i = 0; i < shown; i++) {
      frag.appendChild(createCertCard(filtered[i]));
    }
    gridEl.innerHTML = '';
    gridEl.appendChild(frag);

    if (summaryEl) {
      summaryEl.textContent =
        matchCount !== total
          ? `${matchCount} of ${total} Certificates`
          : `${total} Certificates`;
    }

    if (resetBtn) {
      const isFiltered =
        state.category !== 'all' ||
        state.organization !== 'all' ||
        state.subCategory !== 'all' ||
        state.search.trim() !== '';
      resetBtn.classList.toggle('is-hidden', !isFiltered);
    }

    if (noResultsEl) {
      noResultsEl.style.display = matchCount === 0 ? 'block' : 'none';
    }

    if (footerEl) {
      footerEl.classList.toggle('is-hidden', matchCount === 0);
    }

    if (showingTextEl) {
      showingTextEl.textContent = `Showing ${shown} of ${matchCount} certificate${
        matchCount === 1 ? '' : 's'
      }`;
    }

    const remaining = matchCount - shown;
    if (showMoreBtn) {
      if (remaining > 0) {
        const nextBatch = Math.min(CERT_PAGE_SIZE, remaining);
        showMoreBtn.textContent = `Show ${nextBatch} More (${remaining} left)`;
        showMoreBtn.classList.remove('is-hidden');
      } else {
        showMoreBtn.classList.add('is-hidden');
      }
    }

    if (showAllBtn) {
      if (remaining > 0) {
        showAllBtn.textContent = `Show All (${matchCount})`;
        showAllBtn.classList.remove('is-hidden');
      } else {
        showAllBtn.classList.add('is-hidden');
      }
    }

    if (showLessBtn) {
      showLessBtn.classList.toggle('is-hidden', shown <= CERT_PAGE_SIZE);
    }
  }

  if (orgSelect) {
    orgSelect.addEventListener('change', e => {
      state.organization = e.target.value || 'all';
      state.visibleCount = CERT_PAGE_SIZE;
      render();
    });
  }

  if (subCatSelect) {
    subCatSelect.addEventListener('change', e => {
      state.subCategory = e.target.value || 'all';
      state.visibleCount = CERT_PAGE_SIZE;
      render();
    });
  }

  if (searchInput) {
    searchInput.addEventListener('input', e => {
      state.search = e.target.value;
      state.visibleCount = CERT_PAGE_SIZE;
      render();
    });
  }

  if (resetBtn) {
    resetBtn.addEventListener('click', () => {
      state.category = 'all';
      state.organization = 'all';
      state.subCategory = 'all';
      state.search = '';
      state.visibleCount = CERT_PAGE_SIZE;
      if (searchInput) searchInput.value = '';
      if (orgSelect) orgSelect.value = 'all';
      if (catTabsEl) {
        catTabsEl.querySelectorAll('.filter-btn').forEach(b => {
          b.classList.toggle('active', b.getAttribute('data-filter') === 'all');
        });
      }
      rebuildSubCategorySelect();
      render();
    });
  }

  if (showMoreBtn) {
    showMoreBtn.addEventListener('click', () => {
      state.visibleCount += CERT_PAGE_SIZE;
      render();
    });
  }

  if (showAllBtn) {
    showAllBtn.addEventListener('click', () => {
      state.visibleCount = getFilteredItems().length;
      render();
    });
  }

  if (showLessBtn) {
    showLessBtn.addEventListener('click', () => {
      state.visibleCount = CERT_PAGE_SIZE;
      render();
      if (sectionEl) {
        sectionEl.scrollIntoView({ behavior: 'smooth', block: 'start' });
      }
    });
  }

  buildCategoryPills();
  buildOrgSelect();
  rebuildSubCategorySelect();
  render();

  // Optional background sync with Google Sheets when served over HTTP(S)
  if (
    window.location &&
    (window.location.protocol === 'http:' || window.location.protocol === 'https:') &&
    typeof fetch === 'function'
  ) {
    fetch(CERT_SHEET_CSV_URL)
      .then(resp => (resp.ok ? resp.text() : null))
      .then(csvText => {
        if (!csvText) return;
        const liveItems = parseCertSheetCsv(csvText);
        if (liveItems.length > 0) {
          const sortedLive = sortCertifications(liveItems);
          if (JSON.stringify(sortedLive) !== JSON.stringify(state.items)) {
            state.items = sortedLive;
            buildCategoryPills();
            buildOrgSelect();
            rebuildSubCategorySelect();
            render();
          }
        }
      })
      .catch(() => {
        // Keep bundled snapshot silently if offline or blocked
      });
  }
}

// Initialize all features on DOM ready
function initAll() {
  initSmoothScroll();
  initScrollSpy();
  initNewsToggle();
  initPubFilters();
  initProjectFilters();
  initBibtex();
  initCertifications();
  initBackToTop();
}

if (document.readyState === 'loading') {
  document.addEventListener('DOMContentLoaded', initAll);
} else {
  initAll();
}
