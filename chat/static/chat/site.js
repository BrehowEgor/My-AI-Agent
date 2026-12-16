const composer = document.querySelector('[data-compose]');
if (composer) {
  const button = composer.querySelector('button[type="submit"]');
  const prompt = composer.querySelector('textarea');
  const picker = composer.querySelector('input[type="file"]');
  const chip = composer.querySelector('.attachment-chip');
  const model = composer.querySelector('select[name="model"]');
  const status = composer.querySelector('[data-status]');
  const modelStatus = document.querySelector('[data-model-status]');
  let loading = false;
  let sending = false;
  const controls = JSON.parse(document.querySelector('#model-control-data').textContent);
  const dialog = document.querySelector('[data-model-dialog]');
  const settingsButton = composer.querySelector('[data-model-settings]');
  const thinkingButton = composer.querySelector('[data-thinking]');
  const thinkingInput = composer.elements.thinking;
  const sliders = Object.fromEntries([...dialog.querySelectorAll('[data-slider]')].map(el => [el.dataset.slider, el]));
  const values = Object.fromEntries([...dialog.querySelectorAll('[data-value]')].map(el => [el.dataset.value, el]));
  const memory = dialog.querySelector('[data-memory]');
  const progressTemplate = document.querySelector('[data-progress-template]');
  const history = document.querySelector('.history');
  const csrf = () => composer.elements.csrfmiddlewaretoken.value;
  const formatter = new Intl.NumberFormat('ru-RU');
  let appliedModel = model.value;
  let editing = null;
  let draft = null;

  function defaults(id) {
    const {context, gpu_layers, threads} = controls.models[id];
    return {context, gpu_layers, threads};
  }

  const storageKey = id => `ai-agent:model-profile:${id}`;
  function profile(id) {
    const fallback = defaults(id);
    try {
      const saved = JSON.parse(localStorage.getItem(storageKey(id)));
      const max = controls.models[id].layers;
      if (saved && Number.isInteger(saved.context) && saved.context >= controls.minContext && saved.context <= controls.maxContext &&
          Number.isInteger(saved.gpu_layers) && (saved.gpu_layers === 99 || (saved.gpu_layers >= 0 && saved.gpu_layers < max)) &&
          Number.isInteger(saved.threads) && saved.threads >= 1 && saved.threads <= controls.maxThreads) return saved;
    } catch { /* Storage is optional. */ }
    return fallback;
  }

  const profiles = Object.fromEntries(Object.keys(controls.models).map(id => [id, profile(id)]));
  const gpuCount = (id, p) => p.gpu_layers === 99 ? controls.models[id].layers : p.gpu_layers;

  function estimate(id, context, layers) {
    const info = controls.models[id];
    if (!layers) return 0;
    if (info.weights === null || info.kv === null) return null;
    return Math.ceil(550 + (info.weights + info.kv * context / 1024) * layers / info.layers);
  }

  function speedScore(id, p) {
    const fraction = gpuCount(id, p) / controls.models[id].layers;
    const contextScore = Math.log(controls.maxContext / p.context) / Math.log(controls.maxContext / controls.minContext);
    return Math.round(100 * (0.65 * fraction + 0.25 * contextScore + 0.1 * p.threads / controls.maxThreads));
  }

  function drawSettings(speed = speedScore(editing, draft)) {
    const layers = gpuCount(editing, draft);
    const limit = controls.models[editing].layers;
    sliders.context.value = draft.context;
    sliders.layers.value = layers;
    sliders.speed.value = speed;
    values.context.textContent = `${formatter.format(draft.context)} токенов`;
    values.layers.textContent = controls.models[editing].knownLayers ? `${layers} / ${limit}` : (layers ? 'Все доступные' : 'Только CPU');
    values.speed.textContent = `${speed} / 100 · CPU: ${draft.threads} поток(а/ов)`;
    const mb = estimate(editing, draft.context, layers);
    const overflow = mb !== null && controls.vram !== null && mb > controls.vram;
    memory.dataset.warn = String(overflow || layers < limit);
    if (layers === 0) {
      memory.textContent = 'Модель будет работать на CPU и использовать оперативную память.';
    } else {
      let note = mb === null || controls.vram === null ? 'Доступный объём VRAM не определён.'
        : `Оценка VRAM: ${formatter.format(mb)} из ${formatter.format(controls.vram)} МиБ. `;
      if (overflow) note += ' По оценке, выбранная конфигурация не поместится: уменьшите контекст или число GPU-слоёв. При сбое загрузки сайт попробует CPU.';
      else if (layers < limit) note += ' Часть слоёв останется в оперативной памяти.';
      else note += ' Фактическое размещение зависит от свободной видеопамяти.';
      memory.textContent = note;
    }
  }

  function openSettings() {
    if (sending || loading) return;
    editing = model.value;
    draft = {...profiles[editing]};
    dialog.querySelector('h2').textContent = `Настройки: ${model.selectedOptions[0].textContent}`;
    sliders.context.min = controls.minContext;
    sliders.context.max = controls.maxContext;
    sliders.context.step = controls.contextStep;
    sliders.layers.max = controls.models[editing].layers;
    drawSettings();
    dialog.showModal();
  }

  sliders.context.addEventListener('input', () => { draft.context = Number(sliders.context.value); drawSettings(); });
  sliders.layers.addEventListener('input', () => {
    const count = Number(sliders.layers.value);
    draft.gpu_layers = count === controls.models[editing].layers ? 99 : count;
    drawSettings();
  });
  sliders.speed.addEventListener('input', () => {
    const value = Number(sliders.speed.value);
    const speed = value / 100;
    const maxLayers = controls.models[editing].layers;
    let layers = Math.round(maxLayers * Math.min(1, speed * 1.33));
    while (layers > 0 && controls.vram && estimate(editing, draft.context, layers) > controls.vram) layers--;
    draft.gpu_layers = layers === maxLayers ? 99 : layers;
    draft.threads = Math.max(1, Math.round(controls.maxThreads * (0.25 + 0.75 * speed)));
    drawSettings(value);
  });
  sliders.speed.addEventListener('change', () => drawSettings());
  dialog.querySelector('[data-settings-reset]').addEventListener('click', () => { draft = defaults(editing); drawSettings(); });
  dialog.querySelector('[data-settings-cancel]').addEventListener('click', () => dialog.close());
  dialog.querySelector('[data-settings-apply]').addEventListener('click', () => {
    const id = editing;
    const pending = {...draft};
    dialog.close();
    preload(id, pending);
  });
  dialog.addEventListener('close', () => { model.value = appliedModel; });
  let pressedBackdrop = false;
  function isBackdrop(event) {
    const rect = dialog.getBoundingClientRect();
    return event.target === dialog && (event.clientX < rect.left || event.clientX > rect.right ||
      event.clientY < rect.top || event.clientY > rect.bottom);
  }
  dialog.addEventListener('pointerdown', event => { pressedBackdrop = isBackdrop(event); });
  dialog.addEventListener('click', event => {
    if (pressedBackdrop && isBackdrop(event)) dialog.close();
    pressedBackdrop = false;
  });
  settingsButton.addEventListener('click', openSettings);

  let scrollFrame = null;
  function scrollChatToBottom() {
    if (scrollFrame !== null) return;
    scrollFrame = requestAnimationFrame(() => {
      scrollFrame = null;
      history.scrollTop = history.scrollHeight;
    });
  }

  function showSteps(progress, steps) {
    if (!Array.isArray(steps)) return;
    const progressList = progress.querySelector('ol');
    if (JSON.stringify(steps) === JSON.stringify([...progressList.children].map(el => el.textContent))) return;
    progressList.replaceChildren(...steps.map(step => {
      const li = document.createElement('li');
      li.textContent = step;
      return li;
    }));
    scrollChatToBottom();
  }

  history.addEventListener('click', async event => {
    const copy = event.target.closest('[data-copy-message]');
    if (!copy || copy.disabled) return;
    const text = copy.closest('.message').querySelector('.text').textContent;
    const label = copy.title;
    function feedback(state, text) {
      copy.dataset.copyState = state;
      copy.title = text;
      copy.setAttribute('aria-label', text);
    }
    copy.disabled = true;
    try {
      try {
        await navigator.clipboard.writeText(text);
      } catch {
        const area = document.createElement('textarea');
        area.value = text;
        area.style.cssText = 'position:fixed;opacity:0;pointer-events:none';
        document.body.append(area);
        try {
          area.select();
          if (!document.execCommand('copy')) throw new Error('Clipboard unavailable');
        } finally {
          area.remove();
        }
      }
      feedback('ok', 'Скопировано');
    } catch {
      feedback('error', 'Не удалось скопировать');
    } finally {
      setTimeout(() => {
        delete copy.dataset.copyState;
        copy.title = label;
        copy.setAttribute('aria-label', label);
        copy.disabled = false;
      }, 1400);
    }
  });

  function showFile() {
    chip.hidden = !picker.files.length;
    chip.querySelector('[data-filename]').textContent = picker.files[0]?.name || '';
  }
  function resizePrompt() {
    prompt.style.height = 'auto';
    prompt.style.height = `${prompt.scrollHeight}px`;
  }
  prompt.addEventListener('input', resizePrompt);
  window.addEventListener('resize', resizePrompt);
  picker.addEventListener('change', showFile);
  chip.querySelector('[data-remove]').addEventListener('click', () => {
    picker.value = '';
    showFile();
  });
  const thinkingByModel = new Map();
  function updateThinking() {
    const supported = controls.models[appliedModel].thinking;
    const active = supported && (thinkingByModel.get(appliedModel) ?? readThinking(appliedModel));
    thinkingButton.disabled = !supported || sending;
    thinkingButton.title = supported ? 'Режим рассуждения модели' : 'Эта модель не поддерживает DeepThink';
    thinkingButton.setAttribute('aria-pressed', String(active));
    thinkingInput.value = active ? '1' : '0';
  }
  function readThinking(id) {
    try { return sessionStorage.getItem(`ai-agent:thinking:${id}`) === '1'; } catch { return false; }
  }
  thinkingButton.addEventListener('click', () => {
    if (thinkingButton.disabled) return;
    const active = thinkingInput.value !== '1';
    thinkingByModel.set(appliedModel, active);
    try { sessionStorage.setItem(`ai-agent:thinking:${appliedModel}`, active ? '1' : '0'); } catch { /* Optional. */ }
    updateThinking();
  });

  async function preload(id, pending) {
    if (loading || sending) return;
    loading = button.disabled = model.disabled = settingsButton.disabled = true;
    modelStatus.textContent = 'Загрузка…';
    try {
      const response = await fetch(composer.dataset.preload, {
        method: 'POST', credentials: 'same-origin',
        headers: {'X-CSRFToken': csrf()},
        body: new URLSearchParams({model: id, ...pending}),
      });
      const data = await response.json();
      if (!response.ok) {
        modelStatus.textContent = data.error || 'Не удалось загрузить модель.';
        return;
      }
      appliedModel = id;
      profiles[id] = pending;
      try { localStorage.setItem(storageKey(id), JSON.stringify(pending)); } catch { /* Optional. */ }
      updateThinking();
      modelStatus.textContent = `Готова · ${data.device}${data.device === 'CPU' && pending.gpu_layers > 0 ? ' (переход с GPU)' : ''}`;
    } catch {
      modelStatus.textContent = 'Не удалось связаться с сервером модели.';
    } finally {
      model.value = appliedModel;
      loading = button.disabled = model.disabled = settingsButton.disabled = false;
    }
  }

  prompt.addEventListener('keydown', event => {
    if (event.key !== 'Enter' || event.shiftKey || event.isComposing || event.keyCode === 229) return;
    event.preventDefault();
    if (!button.disabled && !event.repeat && (prompt.value.trim() || picker.files.length)) composer.requestSubmit(button);
  });
  composer.addEventListener('submit', async event => {
    event.preventDefault();
    if (button.disabled || (!prompt.value.trim() && !picker.files.length)) return;
    sending = true;
    updateThinking();
    button.disabled = settingsButton.disabled = model.disabled = true;
    status.textContent = '';
    const formData = new FormData(composer);
    const sentPrompt = prompt.value;
    if (!sentPrompt.trim()) formData.set('search', '0');
    formData.delete('model'); // The server holds the session-wide selection, even across tabs.
    const runId = crypto.randomUUID();
    formData.set('run_id', runId);
    const bubble = document.createElement('article');
    bubble.className = 'message human pending-message';
    const author = document.createElement('div');
    author.className = 'author';
    author.textContent = 'Вы';
    const text = document.createElement('div');
    text.className = 'text';
    text.textContent = [sentPrompt.trim(), picker.files[0]?.name].filter(Boolean).join('\n');
    const intro = history.querySelector('.intro');
    if (intro) intro.hidden = true;
    bubble.append(author, text);
    const progress = progressTemplate.content.firstElementChild.cloneNode(true);
    history.append(bubble, progress);
    showSteps(progress, ['Запрос отправлен']);
    scrollChatToBottom();
    let finished = false;
    let saved = false;
    let timer;
    async function poll() {
      try {
        const url = new URL(composer.dataset.progressUrl, location.href);
        url.searchParams.set('run_id', runId);
        const response = await fetch(url, {cache: 'no-store'});
        const data = await response.json();
        if (!finished && data.steps?.length) showSteps(progress, ['Запрос отправлен', ...data.steps]);
      } catch { /* A transient polling error does not cancel generation. */ }
      if (!finished) timer = setTimeout(poll, 450);
    }
    timer = setTimeout(poll, 250);
    try {
      prompt.value = '';
      resizePrompt();
      const response = await fetch(location.href, {method: 'POST', headers: {'X-Chat-Async': '1', 'X-CSRFToken': csrf()}, body: formData});
      const data = await response.json();
      const steps = ['Запрос отправлен', ...(data.steps || [])];
      if (!response.ok || !data.url) {
        showSteps(progress, steps);
        status.textContent = data.error || 'Не удалось получить ответ.';
        if (formData.get('search') === '1') refreshSearch();
        return;
      }
      showSteps(progress, steps);
      saved = true;
      location.assign(data.url);
    } catch {
      showSteps(progress, ['Запрос отправлен', 'Связь с сервером прервалась']);
      status.textContent = 'Не удалось получить ответ сервера.';
    } finally {
      finished = true;
      clearTimeout(timer);
      sending = false;
      updateThinking();
      button.disabled = settingsButton.disabled = model.disabled = false;
      if (!saved) {
        if (!prompt.value) {
          prompt.value = sentPrompt;
          resizePrompt();
        }
        bubble.remove();
        progress.remove();
        if (intro) intro.hidden = false;
      }
    }
  });
  const searchButton = composer.querySelector('[data-search]');
  const searchControl = composer.querySelector('[data-search-control]');
  const searchInput = composer.elements.namedItem('search');
  let checkingSearch = false;
  let searchEnabled = readSearchPreference();

  function readSearchPreference() {
    try { return sessionStorage.getItem('ai-agent:search') === '1'; } catch { return false; }
  }

  function updateSearchToggle() {
    const active = searchEnabled && !searchButton.disabled;
    searchInput.value = active ? '1' : '0';
    searchButton.setAttribute('aria-pressed', String(active));
  }

  function showSearchState(state, label) {
    searchButton.disabled = state !== 'ready';
    searchControl.title = label;
    searchButton.setAttribute('aria-label', `Search — ${label}`);
    updateSearchToggle();
  }

  async function refreshSearch() {
    if (!searchButton.dataset.searchUrl || checkingSearch) return;
    checkingSearch = true;
    try {
      const response = await fetch(searchButton.dataset.searchUrl, {cache: 'no-store', signal: AbortSignal.timeout(4500)});
      if (!response.ok) throw new Error('Search status unavailable');
      const data = await response.json();
      showSearchState(data.state, data.label);
    } catch {
      showSearchState('unavailable', navigator.onLine ? 'Не удалось проверить доступность поиска' : 'Нет сети');
    } finally {
      checkingSearch = false;
    }
  }

  searchButton.addEventListener('click', () => {
    if (sending || searchButton.disabled) return;
    searchEnabled = !searchEnabled;
    try { sessionStorage.setItem('ai-agent:search', searchEnabled ? '1' : '0'); } catch { /* Optional. */ }
    updateSearchToggle();
  });
  if (searchButton.dataset.searchUrl) {
    refreshSearch();
    setInterval(() => { if (!document.hidden) refreshSearch(); }, 8000);
    window.addEventListener('online', refreshSearch);
    window.addEventListener('offline', refreshSearch);
    document.addEventListener('visibilitychange', () => { if (!document.hidden) refreshSearch(); });
  }
  model.addEventListener('change', openSettings);
  window.addEventListener('pageshow', event => {
    if (!event.persisted) {
      scrollChatToBottom();
      return;
    }
    sending = false;
    searchEnabled = readSearchPreference();
    updateSearchToggle();
    refreshSearch();
    updateThinking();
    showFile();
    resizePrompt();
  });
  showFile();
  updateThinking();
  resizePrompt();
  scrollChatToBottom();
}
const threadMenu = document.querySelector('[data-thread-menu]');
if (threadMenu) {
  const sidebar = document.querySelector('.sidebar');
  const exportLink = threadMenu.querySelector('[data-thread-export]');
  const deleteForm = threadMenu.querySelector('[data-delete]');
  let trigger = null;

  function closeMenu(restoreFocus = false) {
    if (threadMenu.hidden) return;
    threadMenu.hidden = true;
    trigger?.setAttribute('aria-expanded', 'false');
    if (restoreFocus) trigger?.focus({preventScroll: true});
    trigger = null;
  }

  function openMenu(row, x, y) {
    closeMenu();
    trigger = row.querySelector('[data-thread-options]');
    trigger.setAttribute('aria-expanded', 'true');
    deleteForm.action = row.dataset.deleteUrl;
    if (exportLink) {
      exportLink.hidden = !row.dataset.exportUrl;
      if (row.dataset.exportUrl) exportLink.href = row.dataset.exportUrl;
    }
    threadMenu.hidden = false;
    threadMenu.style.left = `${Math.max(8, Math.min(x, innerWidth - threadMenu.offsetWidth - 8))}px`;
    threadMenu.style.top = `${Math.max(8, Math.min(y, innerHeight - threadMenu.offsetHeight - 8))}px`;
    threadMenu.querySelector('a:not([hidden]), button')?.focus({preventScroll: true});
  }

  sidebar.addEventListener('contextmenu', event => {
    const row = event.target.closest('[data-thread]');
    if (!row) return;
    event.preventDefault();
    const rect = row.getBoundingClientRect();
    openMenu(row, event.clientX || rect.left, event.clientY || rect.bottom);
  });
  sidebar.addEventListener('click', event => {
    const button = event.target.closest('[data-thread-options]');
    if (!button) return;
    if (trigger === button) { closeMenu(true); return; }
    const rect = button.getBoundingClientRect();
    openMenu(button.closest('[data-thread]'), rect.left, rect.bottom + 4);
  });
  document.addEventListener('pointerdown', event => {
    if (!threadMenu.contains(event.target) && !event.target.closest('[data-thread-options]')) closeMenu();
  });
  document.addEventListener('focusin', event => {
    if (!threadMenu.contains(event.target) && event.target !== trigger) closeMenu();
  });
  document.addEventListener('keydown', event => {
    if (event.key === 'Escape' && !threadMenu.hidden) {
      event.preventDefault();
      closeMenu(true);
    }
  });
  exportLink?.addEventListener('click', () => closeMenu(true));
  window.addEventListener('resize', () => closeMenu());
  sidebar.addEventListener('scroll', () => closeMenu(), true);
  window.addEventListener('pageshow', () => closeMenu());
}
document.querySelector('[data-delete]')?.addEventListener('submit', event => {
  if (!window.confirm('Удалить этот диалог и его историю?')) event.preventDefault();
});
