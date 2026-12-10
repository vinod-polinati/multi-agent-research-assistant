/* ═══════════════════════════════════════════════════════════════
   Multi-Agent Research Assistant — Frontend Application
   ═══════════════════════════════════════════════════════════════ */

(() => {
    'use strict';

    // ── API Configuration ─────────────────────────────────────────
    // When hosted on Vercel separately from the backend, point to Render.
    // Everywhere else (localhost, Docker, custom domain served by FastAPI), use relative paths.
    const API_BASE = window.__API_BASE__
        || (window.location.hostname.endsWith('.vercel.app')
            ? 'https://multi-agent-research-assistant-backend-qej7.onrender.com'
            : '');

    const MAX_TOPIC_CHARS = 500;
    const HISTORY_KEY = 'research_history_v1';
    const THEME_KEY = 'research_theme';
    const MAX_HISTORY_ITEMS = 20;
    const MAX_SSE_RECONNECTS = 6;

    // ── State ─────────────────────────────────────────────────────
    let currentJobId = null;
    let currentDepth = 'quick';
    let activeJobTopic = '';
    let activeJobDepth = 'quick';
    let currentReportMarkdown = '';
    let currentSources = { web: [], papers: [] };
    let activeSourceFilter = 'all';
    let eventSource = null;
    let sseReconnectAttempts = 0;
    let timerInterval = null;
    let progressStartedAt = null;
    let lastLoggedKey = null;
    let lastNodeIdx = -1;
    let iterationCount = 1;
    let tocObserver = null;

    // ── Elements ──────────────────────────────────────────────────
    const $ = (sel) => document.querySelector(sel);

    const toastContainer = $('#toast-container');
    const themeToggleBtn = $('#theme-toggle-btn');
    const themeIcon = $('#theme-icon');

    const historyToggleBtn = $('#history-toggle-btn');
    const historyDrawer = $('#history-drawer');
    const historyList = $('#history-list');
    const historyEmpty = $('#history-empty');
    const historyCount = $('#history-count');
    const refreshHistoryBtn = $('#refresh-history-btn');

    const inputSection = $('#input-section');
    const progressSection = $('#progress-section');
    const reportSection = $('#report-section');

    const topicInput = $('#topic-input');
    const inputError = $('#input-error');
    const charCounter = $('#char-counter');
    const startBtn = $('#start-btn');
    const depthHint = $('#depth-hint');

    const progressTopic = $('#progress-topic');
    const progressDepthChip = $('#progress-depth-chip');
    const progressTimer = $('#progress-timer');
    const progressBadge = $('#progress-badge');
    const progressBarTrack = $('#progress-bar-track');
    const progressBar = $('#progress-bar');
    const progressMessage = $('#progress-message');
    const liveInsights = $('#live-insights');
    const liveWebCount = $('#live-web-count');
    const livePaperCount = $('#live-paper-count');
    const liveCriticScore = $('#live-critic-score');
    const liveSubquestionsWrap = $('#live-subquestions-wrap');
    const liveSubquestions = $('#live-subquestions');
    const liveCritiqueWrap = $('#live-critique-wrap');
    const liveCritiqueGaps = $('#live-critique-gaps');
    const activityLog = $('#activity-log');
    const activityIteration = $('#activity-iteration');
    const stopResearchBtn = $('#stop-research-btn');
    const cancelProgressBtn = $('#cancel-progress-btn');
    const retryBtn = $('#retry-btn');

    const reportMeta = $('#report-meta');
    const reportErrorsBanner = $('#report-errors-banner');
    const reportErrorsList = $('#report-errors-list');
    const toggleErrorsBtn = $('#toggle-errors-btn');
    const tabReport = $('#tab-report');
    const tabSources = $('#tab-sources');
    const sourcesTabCount = $('#sources-tab-count');
    const reportView = $('#report-view');
    const reportContent = $('#report-content');
    const sourcesPanel = $('#sources-panel');
    const sourcesSearch = $('#sources-search');
    const sourcesList = $('#sources-list');
    const sourcesEmpty = $('#sources-empty');
    const copyMdBtn = $('#copy-md-btn');
    const downloadBtn = $('#download-btn');
    const printBtn = $('#print-btn');
    const newResearchBtn = $('#new-research-btn');

    const tocSidebar = $('#toc-sidebar');
    const tocNav = $('#toc-nav');
    const tocMobile = $('#toc-mobile');
    const tocMobileNav = $('#toc-mobile-nav');
    const backToTopBtn = $('#back-to-top-btn');

    // ── Toast notifications ───────────────────────────────────────
    function showToast(message, type = 'info', duration = 4500) {
        const toast = document.createElement('div');
        toast.className = `toast toast--${type}`;

        const iconMap = { error: '⚠️', success: '✅', info: 'ℹ️' };
        const iconSpan = document.createElement('span');
        iconSpan.className = 'toast__icon';
        iconSpan.textContent = iconMap[type] || 'ℹ️';

        const textSpan = document.createElement('span');
        textSpan.className = 'toast__message';
        textSpan.textContent = message;

        const closeBtn = document.createElement('button');
        closeBtn.className = 'toast__close';
        closeBtn.type = 'button';
        closeBtn.setAttribute('aria-label', 'Dismiss notification');
        closeBtn.textContent = '×';

        const dismiss = () => {
            toast.classList.add('toast--leaving');
            setTimeout(() => toast.remove(), 220);
        };
        closeBtn.addEventListener('click', dismiss);

        toast.append(iconSpan, textSpan, closeBtn);
        toastContainer.appendChild(toast);

        if (duration > 0) {
            setTimeout(dismiss, duration);
        }
    }

    // ── Theme toggle ──────────────────────────────────────────────
    function syncThemeUI() {
        const isLight = document.documentElement.getAttribute('data-theme') === 'light';
        themeIcon.textContent = isLight ? '🌙' : '☀️';
        themeToggleBtn.setAttribute(
            'aria-label',
            isLight ? 'Switch to dark theme' : 'Switch to light theme',
        );
    }

    themeToggleBtn.addEventListener('click', () => {
        const isLight = document.documentElement.getAttribute('data-theme') === 'light';
        if (isLight) {
            document.documentElement.removeAttribute('data-theme');
        } else {
            document.documentElement.setAttribute('data-theme', 'light');
        }
        try {
            localStorage.setItem(THEME_KEY, isLight ? 'dark' : 'light');
        } catch (_) { /* ignore storage errors */ }
        syncThemeUI();
    });

    // ── History (Server-backed + localStorage cache) ──────────────
    function loadHistory() {
        try {
            const raw = localStorage.getItem(HISTORY_KEY);
            const parsed = raw ? JSON.parse(raw) : [];
            return Array.isArray(parsed) ? parsed : [];
        } catch {
            return [];
        }
    }

    function saveHistory(items) {
        try {
            localStorage.setItem(HISTORY_KEY, JSON.stringify(items.slice(0, MAX_HISTORY_ITEMS)));
        } catch (_) { /* ignore quota errors */ }
    }

    function upsertHistory(entry) {
        const items = loadHistory().filter((item) => item.jobId !== entry.jobId);
        items.unshift(entry);
        saveHistory(items);
        renderHistory();
    }

    function updateHistoryStatus(jobId, status) {
        const items = loadHistory();
        const target = items.find((item) => item.jobId === jobId);
        if (target) {
            target.status = status;
            saveHistory(items);
            renderHistory();
        }
    }

    async function fetchServerHistory() {
        try {
            const res = await fetch(`${API_BASE}/research?limit=${MAX_HISTORY_ITEMS}`);
            if (!res.ok) return;
            const data = await res.json();
            if (!Array.isArray(data.jobs)) return;
            const normalized = data.jobs.map((job) => ({
                jobId: job.id,
                topic: job.topic,
                depth: job.depth,
                status: job.status,
                createdAt: job.created_at,
            }));
            saveHistory(normalized);
            renderHistory();
        } catch {
            // Fall back silently to localStorage cache
        }
    }

    async function removeHistoryItem(jobId) {
        try {
            const res = await fetch(`${API_BASE}/research/${jobId}`, { method: 'DELETE' });
            if (!res.ok && res.status !== 404) {
                throw new Error(`Delete failed (${res.status})`);
            }
        } catch (err) {
            showToast(err.message || 'Could not delete research job.', 'error');
            return;
        }

        const items = loadHistory().filter((item) => item.jobId !== jobId);
        saveHistory(items);
        if (currentJobId === jobId) {
            returnToInput(false);
        } else {
            renderHistory();
        }
    }

    function formatRelativeTime(iso) {
        if (!iso) return '';
        const diffSec = Math.max(0, Math.floor((Date.now() - new Date(iso).getTime()) / 1000));
        if (diffSec < 60) return 'just now';
        if (diffSec < 3600) return `${Math.floor(diffSec / 60)}m ago`;
        if (diffSec < 86400) return `${Math.floor(diffSec / 3600)}h ago`;
        return `${Math.floor(diffSec / 86400)}d ago`;
    }

    function renderHistory() {
        const items = loadHistory();
        historyList.innerHTML = '';

        if (items.length === 0) {
            historyEmpty.classList.remove('hidden');
            historyCount.classList.add('hidden');
            return;
        }

        historyEmpty.classList.add('hidden');
        historyCount.textContent = String(items.length);
        historyCount.classList.remove('hidden');

        const statusMap = {
            done: 'Done',
            failed: 'Failed',
            cancelled: 'Cancelled',
            pending: 'Pending',
        };

        items.forEach((item) => {
            const li = document.createElement('li');
            li.className = 'history-item';
            if (item.jobId === currentJobId) {
                li.classList.add('history-item--active');
            }

            const btn = document.createElement('button');
            btn.type = 'button';
            btn.className = 'history-item__btn';

            const topicEl = document.createElement('span');
            topicEl.className = 'history-item__topic';
            topicEl.textContent = item.topic || 'Untitled research';

            const metaEl = document.createElement('span');
            metaEl.className = 'history-item__meta';
            const depthLabel = item.depth === 'deep' ? '🔬 Deep' : '⚡ Quick';
            const statusLabel = statusMap[item.status] || 'Running';
            metaEl.textContent = `${depthLabel} · ${statusLabel} · ${formatRelativeTime(item.createdAt)}`;

            btn.append(topicEl, metaEl);
            btn.addEventListener('click', () => {
                toggleHistoryDrawer(false);
                if (item.status === 'cancelled') {
                    topicInput.value = item.topic || '';
                    setDepth(item.depth === 'deep' ? 'deep' : 'quick');
                    updateCharCounter();
                    returnToInput(false);
                    showToast('That job was cancelled. Ready to re-run if needed.', 'info');
                    return;
                }
                openJob(item.jobId, item);
            });

            const delBtn = document.createElement('button');
            delBtn.type = 'button';
            delBtn.className = 'history-item__delete';
            delBtn.setAttribute('aria-label', 'Delete research job');
            delBtn.textContent = '×';
            delBtn.addEventListener('click', (e) => {
                e.stopPropagation();
                removeHistoryItem(item.jobId);
            });

            li.append(btn, delBtn);
            historyList.appendChild(li);
        });
    }

    function toggleHistoryDrawer(forceState) {
        const shouldOpen = typeof forceState === 'boolean'
            ? forceState
            : historyDrawer.classList.contains('hidden');
        historyDrawer.classList.toggle('hidden', !shouldOpen);
        historyToggleBtn.setAttribute('aria-expanded', String(shouldOpen));
        if (shouldOpen) {
            fetchServerHistory();
        }
    }

    historyToggleBtn.addEventListener('click', (e) => {
        e.stopPropagation();
        toggleHistoryDrawer();
    });

    refreshHistoryBtn.addEventListener('click', () => {
        fetchServerHistory();
    });

    document.addEventListener('click', (e) => {
        if (!historyDrawer.classList.contains('hidden')
            && !historyDrawer.contains(e.target)
            && !historyToggleBtn.contains(e.target)) {
            toggleHistoryDrawer(false);
        }
    });

    document.addEventListener('keydown', (e) => {
        if (e.key === 'Escape' && !historyDrawer.classList.contains('hidden')) {
            toggleHistoryDrawer(false);
        }
    });

    // ── URL state helper ──────────────────────────────────────────
    function syncUrlJob(jobId) {
        try {
            const url = new URL(window.location.href);
            if (jobId) {
                url.searchParams.set('job', jobId);
            } else {
                url.searchParams.delete('job');
            }
            window.history.replaceState({}, '', url.toString());
        } catch (_) { /* ignore history errors */ }
    }

    // ── Input controls & char counter ─────────────────────────────
    function updateCharCounter() {
        const len = topicInput.value.length;
        charCounter.textContent = `${len} / ${MAX_TOPIC_CHARS}`;
        charCounter.classList.toggle('char-counter--warn', len >= MAX_TOPIC_CHARS - 50);
    }

    function clearInputError() {
        inputError.textContent = '';
        inputError.classList.add('hidden');
    }

    function showInputError(msg) {
        inputError.textContent = msg;
        inputError.classList.remove('hidden');
        topicInput.classList.add('shake');
        setTimeout(() => topicInput.classList.remove('shake'), 550);
    }

    topicInput.addEventListener('input', () => {
        updateCharCounter();
        if (topicInput.value.trim()) clearInputError();
    });

    topicInput.addEventListener('keydown', (e) => {
        if (e.key === 'Enter') startResearch();
    });

    document.querySelectorAll('.topic-chip').forEach((chip) => {
        chip.addEventListener('click', () => {
            topicInput.value = chip.dataset.topic || '';
            updateCharCounter();
            clearInputError();
            topicInput.focus();
        });
    });

    // ── Depth toggle ──────────────────────────────────────────────
    function setDepth(depth) {
        currentDepth = depth;
        document.querySelectorAll('.depth-btn').forEach((btn) => {
            const active = btn.dataset.depth === depth;
            btn.classList.toggle('active', active);
            btn.setAttribute('aria-pressed', String(active));
        });
        depthHint.textContent = depth === 'quick'
            ? 'Quick mode skips quality review for faster results (~2 min)'
            : 'Deep mode includes critic review and may loop for higher quality (~5 min)';
    }

    document.querySelectorAll('.depth-btn').forEach((btn) => {
        btn.addEventListener('click', () => setDepth(btn.dataset.depth));
    });

    // ── Timer, Activity Log & Live Insights ───────────────────────
    function formatElapsed(ms) {
        const totalSec = Math.max(0, Math.floor(ms / 1000));
        const mins = String(Math.floor(totalSec / 60)).padStart(2, '0');
        const secs = String(totalSec % 60).padStart(2, '0');
        return `${mins}:${secs}`;
    }

    function startTimer(startMs = Date.now()) {
        stopTimer();
        progressStartedAt = startMs;
        progressTimer.textContent = formatElapsed(Date.now() - progressStartedAt);
        timerInterval = setInterval(() => {
            progressTimer.textContent = formatElapsed(Date.now() - progressStartedAt);
        }, 1000);
    }

    function stopTimer() {
        if (timerInterval) {
            clearInterval(timerInterval);
            timerInterval = null;
        }
    }

    function appendActivityLog(status, message) {
        const key = `${status}:${message}`;
        if (key === lastLoggedKey) return;
        lastLoggedKey = key;

        const li = document.createElement('li');
        li.className = 'activity-log__item';

        const timeSpan = document.createElement('span');
        timeSpan.className = 'activity-log__time';
        const now = new Date();
        timeSpan.textContent = now.toLocaleTimeString([], {
            hour: '2-digit',
            minute: '2-digit',
            second: '2-digit',
        });

        const msgSpan = document.createElement('span');
        msgSpan.className = 'activity-log__msg';
        msgSpan.textContent = message;

        li.append(timeSpan, msgSpan);
        activityLog.appendChild(li);
        activityLog.scrollTop = activityLog.scrollHeight;
    }

    function updateLiveInsights(details) {
        if (!details) return;
        liveInsights.classList.remove('hidden');

        const webCount = Number(details.web_count) || 0;
        const paperCount = Number(details.paper_count) || 0;
        liveWebCount.textContent = `🌐 ${webCount} web`;
        livePaperCount.textContent = `📄 ${paperCount} paper${paperCount === 1 ? '' : 's'}`;

        if (Array.isArray(details.sub_questions) && details.sub_questions.length > 0) {
            liveSubquestions.innerHTML = '';
            details.sub_questions.forEach((q) => {
                const li = document.createElement('li');
                li.textContent = String(q);
                liveSubquestions.appendChild(li);
            });
            liveSubquestionsWrap.classList.remove('hidden');
        }

        if (details.critique && typeof details.critique.quality_score !== 'undefined') {
            liveCriticScore.textContent = `⭐ Quality: ${details.critique.quality_score}/10`;
            liveCriticScore.classList.remove('hidden');

            liveCritiqueGaps.innerHTML = '';
            const gaps = Array.isArray(details.critique.gaps) ? details.critique.gaps : [];
            const followUps = Array.isArray(details.follow_up_queries) ? details.follow_up_queries : [];

            gaps.forEach((gap) => {
                const li = document.createElement('li');
                li.textContent = `Gap: ${gap}`;
                liveCritiqueGaps.appendChild(li);
            });
            followUps.forEach((fq) => {
                const li = document.createElement('li');
                li.textContent = `Follow-up: ${fq}`;
                liveCritiqueGaps.appendChild(li);
            });

            liveCritiqueWrap.classList.toggle('hidden', liveCritiqueGaps.children.length === 0);
        }
    }

    // ── Start & Cancel research ───────────────────────────────────
    startBtn.addEventListener('click', startResearch);

    async function startResearch() {
        const topic = topicInput.value.trim();
        if (!topic) {
            showInputError('Please enter a research topic.');
            topicInput.focus();
            return;
        }
        clearInputError();

        startBtn.disabled = true;
        startBtn.innerHTML = '<span class="spinner"></span> Starting...';

        try {
            const res = await fetch(`${API_BASE}/research`, {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ topic, depth: currentDepth }),
            });
            const data = await res.json().catch(() => ({}));
            if (!res.ok || !data.job_id) {
                throw new Error(data.detail || `Request failed (${res.status})`);
            }

            currentJobId = data.job_id;
            syncUrlJob(currentJobId);
            upsertHistory({
                jobId: currentJobId,
                topic,
                depth: currentDepth,
                status: 'running',
                createdAt: new Date().toISOString(),
            });

            enterProgressView(topic, currentDepth);
            connectSSE(currentJobId);
        } catch (err) {
            showToast(`Failed to start research: ${err.message}`, 'error');
        } finally {
            startBtn.disabled = false;
            startBtn.innerHTML = 'Start Research <span class="btn-arrow" aria-hidden="true">→</span>';
        }
    }

    stopResearchBtn.addEventListener('click', async () => {
        if (!currentJobId) return;
        const jobIdToCancel = currentJobId;
        stopResearchBtn.disabled = true;
        stopResearchBtn.textContent = 'Stopping...';

        try {
            const res = await fetch(`${API_BASE}/research/${jobIdToCancel}/cancel`, {
                method: 'POST',
            });
            if (!res.ok && res.status !== 404) {
                const errData = await res.json().catch(() => ({}));
                throw new Error(errData.detail || `Cancel failed (${res.status})`);
            }
            updateHistoryStatus(jobIdToCancel, 'cancelled');
            showToast('Research stopped. No further API calls will run.', 'info');
            returnToInput(false);
        } catch (err) {
            showToast(`Could not cancel job: ${err.message}`, 'error');
        } finally {
            stopResearchBtn.disabled = false;
            stopResearchBtn.textContent = '🛑 Stop Research';
        }
    });

    function enterProgressView(topic, depth, startedAtMs = Date.now()) {
        inputSection.classList.add('hidden');
        reportSection.classList.add('hidden');
        progressSection.classList.remove('hidden');

        activeJobTopic = topic || topicInput.value.trim();
        activeJobDepth = depth || currentDepth;
        sseReconnectAttempts = 0;

        progressTopic.textContent = topic || 'Researching...';
        progressDepthChip.textContent = depth === 'deep' ? '🔬 Deep' : '⚡ Quick';
        resetPipeline(depth);
        startTimer(startedAtMs);
        appendActivityLog('init', 'Connected to research pipeline');
    }

    function setProgressTerminalState(badgeText, message) {
        if (eventSource) {
            eventSource.close();
            eventSource = null;
        }
        stopTimer();
        progressMessage.textContent = message;
        progressBadge.textContent = badgeText;
        progressBadge.className = 'badge badge--error';
        stopResearchBtn.classList.add('hidden');
        cancelProgressBtn.textContent = '← Edit Topic';
        retryBtn.classList.remove('hidden');
    }

    // ── SSE streaming ─────────────────────────────────────────────
    function connectSSE(jobId) {
        if (eventSource) eventSource.close();
        eventSource = new EventSource(`${API_BASE}/research/${jobId}/stream`);

        eventSource.addEventListener('status', (e) => {
            sseReconnectAttempts = 0;
            const data = JSON.parse(e.data);
            updateProgress(data);

            if (data.status === 'done') {
                eventSource.close();
                stopTimer();
                updateHistoryStatus(jobId, 'done');
                fetchReport(jobId);
            } else if (data.status === 'failed') {
                updateHistoryStatus(jobId, 'failed');
                setProgressTerminalState('failed', data.message);
                showToast('Research failed. You can try again.', 'error');
            } else if (data.status === 'cancelled') {
                updateHistoryStatus(jobId, 'cancelled');
                setProgressTerminalState('cancelled', data.message);
            }
        });

        eventSource.onerror = () => {
            if (eventSource) {
                eventSource.close();
                eventSource = null;
            }
            setTimeout(() => recoverAfterStreamError(jobId), 2000);
        };
    }

    async function recoverAfterStreamError(jobId) {
        if (currentJobId !== jobId) return;

        try {
            const res = await fetch(`${API_BASE}/research/${jobId}/report`);
            if (currentJobId !== jobId) return;

            if (res.status === 202) {
                if (sseReconnectAttempts < MAX_SSE_RECONNECTS) {
                    sseReconnectAttempts += 1;
                    appendActivityLog('reconnect', `Reconnecting live stream (${sseReconnectAttempts}/${MAX_SSE_RECONNECTS})...`);
                    connectSSE(jobId);
                } else {
                    setTimeout(() => fetchReport(jobId), 3000);
                }
                return;
            }
            if (res.status === 404) {
                updateHistoryStatus(jobId, 'failed');
                setProgressTerminalState(
                    'lost',
                    '❌ Job not found on server (the backend may have restarted or redeployed). Click Try Again to re-run.',
                );
                showToast('Research session expired on server. Click Try Again to re-run.', 'error');
                return;
            }
            if (res.status === 409) {
                updateHistoryStatus(jobId, 'cancelled');
                setProgressTerminalState('cancelled', '🛑 Research cancelled.');
                return;
            }
            const data = await res.json().catch(() => ({}));
            if (!res.ok) {
                throw new Error(data.detail || `Failed to load report (${res.status})`);
            }
            stopTimer();
            updateHistoryStatus(jobId, 'done');
            showReport(data);
        } catch (err) {
            if (sseReconnectAttempts < MAX_SSE_RECONNECTS) {
                sseReconnectAttempts += 1;
                setTimeout(() => recoverAfterStreamError(jobId), 3000);
                return;
            }
            setProgressTerminalState('failed', `❌ ${err.message || 'Lost connection to server'}`);
        }
    }

    function updateProgress(data) {
        const pct = Math.max(0, Math.min(100, Number(data.progress) || 0));
        progressBar.style.width = `${pct}%`;
        progressBarTrack.setAttribute('aria-valuenow', String(pct));
        progressMessage.textContent = data.message;
        progressBadge.textContent = data.status;

        appendActivityLog(data.status, data.message);
        updateLiveInsights(data.details);

        // Highlight active pipeline node
        if (data.node) {
            const nodes = Array.from(document.querySelectorAll('.pipeline-node'));
            const activeIdx = nodes.findIndex((n) => n.dataset.agent === data.node);

            if (activeIdx !== -1 && lastNodeIdx !== -1 && activeIdx < lastNodeIdx) {
                iterationCount += 1;
                activityIteration.textContent = `Iteration ${iterationCount}`;
                activityIteration.classList.remove('hidden');
                appendActivityLog('loop', `Critic requested follow-up research (Iteration ${iterationCount})`);
            }
            if (activeIdx !== -1) {
                lastNodeIdx = activeIdx;
            }

            nodes.forEach((n, idx) => {
                if (n.classList.contains('skipped')) return;
                n.classList.toggle('active', idx === activeIdx);
                n.classList.toggle('completed', activeIdx !== -1 && idx < activeIdx);
            });
        }
    }

    function resetPipeline(depth = currentDepth) {
        document.querySelectorAll('.pipeline-node').forEach((n) => {
            n.classList.remove('active', 'completed', 'skipped');
            if (n.dataset.agent === 'critic' && depth === 'quick') {
                n.classList.add('skipped');
            }
        });
        progressBar.style.width = '0%';
        progressBarTrack.setAttribute('aria-valuenow', '0');
        progressBadge.textContent = 'planning';
        progressBadge.className = 'badge';
        progressMessage.textContent = 'Initializing agents...';
        activityLog.innerHTML = '';
        activityIteration.classList.add('hidden');

        liveInsights.classList.add('hidden');
        liveWebCount.textContent = '🌐 0 web';
        livePaperCount.textContent = '📄 0 papers';
        liveCriticScore.classList.add('hidden');
        liveSubquestions.innerHTML = '';
        liveSubquestionsWrap.classList.add('hidden');
        liveCritiqueGaps.innerHTML = '';
        liveCritiqueWrap.classList.add('hidden');

        lastLoggedKey = null;
        lastNodeIdx = -1;
        iterationCount = 1;
        stopResearchBtn.classList.remove('hidden');
        stopResearchBtn.disabled = false;
        stopResearchBtn.textContent = '🛑 Stop Research';
        cancelProgressBtn.textContent = '← Leave Running';
        retryBtn.classList.add('hidden');
    }

    // ── Fetch / Open job ──────────────────────────────────────────
    async function openJob(jobId, historyItem = null) {
        if (eventSource) {
            eventSource.close();
            eventSource = null;
        }
        stopTimer();

        currentJobId = jobId;
        syncUrlJob(jobId);
        renderHistory();

        try {
            const res = await fetch(`${API_BASE}/research/${jobId}/report`);
            if (res.status === 202) {
                const topic = historyItem?.topic || 'Resuming research...';
                const depth = historyItem?.depth || 'quick';
                const startedAt = historyItem?.createdAt
                    ? new Date(historyItem.createdAt).getTime()
                    : Date.now();
                enterProgressView(topic, depth, startedAt);
                connectSSE(jobId);
                return;
            }
            if (res.status === 409) {
                updateHistoryStatus(jobId, 'cancelled');
                if (historyItem?.topic) {
                    topicInput.value = historyItem.topic;
                    updateCharCounter();
                }
                showToast('That research job was cancelled.', 'info');
                returnToInput(false);
                return;
            }
            const data = await res.json().catch(() => ({}));
            if (!res.ok) {
                throw new Error(data.detail || `Job not found (${res.status})`);
            }
            updateHistoryStatus(jobId, 'done');
            showReport(data);
        } catch (err) {
            showToast(err.message || 'Could not load that research job.', 'error');
            syncUrlJob(null);
            returnToInput(false);
        }
    }

    async function fetchReport(jobId) {
        if (currentJobId !== jobId) return;

        try {
            const res = await fetch(`${API_BASE}/research/${jobId}/report`);
            if (currentJobId !== jobId) return;

            if (res.status === 202) {
                setTimeout(() => fetchReport(jobId), 3000);
                return;
            }
            if (res.status === 404) {
                updateHistoryStatus(jobId, 'failed');
                setProgressTerminalState(
                    'lost',
                    '❌ Job not found on server (the backend may have restarted or redeployed). Click Try Again to re-run.',
                );
                return;
            }
            if (res.status === 409) {
                updateHistoryStatus(jobId, 'cancelled');
                setProgressTerminalState('cancelled', '🛑 Research cancelled.');
                return;
            }
            const data = await res.json().catch(() => ({}));
            if (!res.ok) {
                throw new Error(data.detail || `Failed to load report (${res.status})`);
            }
            stopTimer();
            updateHistoryStatus(jobId, 'done');
            showReport(data);
        } catch (err) {
            setProgressTerminalState('failed', `❌ ${err.message || 'Failed to retrieve report'}`);
        }
    }

    function showReport(data) {
        progressSection.classList.add('hidden');
        inputSection.classList.add('hidden');
        reportSection.classList.remove('hidden');

        currentReportMarkdown = data.markdown || '';
        reportContent.innerHTML = renderMarkdown(currentReportMarkdown);
        enhanceReportContent();
        buildTableOfContents();

        const meta = data.metadata || {};
        if (meta.topic) {
            upsertHistory({
                jobId: currentJobId,
                topic: meta.topic,
                depth: meta.depth || currentDepth,
                status: 'done',
                createdAt: loadHistory().find((h) => h.jobId === currentJobId)?.createdAt
                    || new Date().toISOString(),
            });
        }

        const sources = data.sources || {};
        currentSources = {
            web: Array.isArray(sources.web) ? sources.web : [],
            papers: Array.isArray(sources.papers) ? sources.papers : [],
        };
        const totalSources = currentSources.web.length + currentSources.papers.length;
        sourcesTabCount.textContent = String(totalSources || meta.sources_count || 0);
        sourcesSearch.value = '';
        setSourceFilter('all');
        setActiveTab('report');

        const duration = meta.duration_seconds
            ? `${Math.round(meta.duration_seconds)}s`
            : 'N/A';
        const sourcesCount = meta.sources_count ?? totalSources;
        const iterations = meta.iterations ?? 1;

        reportMeta.innerHTML = `
            <span class="meta-chip">📊 ${sourcesCount} sources</span>
            <span class="meta-chip">🔄 ${iterations} iteration${iterations > 1 ? 's' : ''}</span>
            <span class="meta-chip">⏱️ ${duration}</span>
            <span class="meta-chip">${meta.depth === 'deep' ? '🔬 Deep' : '⚡ Quick'}</span>
        `;

        renderReportErrors(meta.errors);
    }

    function renderReportErrors(errors) {
        reportErrorsList.innerHTML = '';
        reportErrorsList.classList.add('hidden');
        toggleErrorsBtn.textContent = 'Show details';

        if (!Array.isArray(errors) || errors.length === 0) {
            reportErrorsBanner.classList.add('hidden');
            return;
        }

        errors.forEach((errMsg) => {
            const li = document.createElement('li');
            li.textContent = String(errMsg);
            reportErrorsList.appendChild(li);
        });
        reportErrorsBanner.classList.remove('hidden');
    }

    toggleErrorsBtn.addEventListener('click', () => {
        const isHidden = reportErrorsList.classList.toggle('hidden');
        toggleErrorsBtn.textContent = isHidden ? 'Show details' : 'Hide details';
    });

    // ── Report | Sources Tabs ─────────────────────────────────────
    function setActiveTab(tabName) {
        const isReport = tabName === 'report';
        tabReport.classList.toggle('active', isReport);
        tabReport.setAttribute('aria-selected', String(isReport));
        tabSources.classList.toggle('active', !isReport);
        tabSources.setAttribute('aria-selected', String(!isReport));

        reportView.classList.toggle('hidden', !isReport);
        sourcesPanel.classList.toggle('hidden', isReport);
    }

    tabReport.addEventListener('click', () => setActiveTab('report'));
    tabSources.addEventListener('click', () => setActiveTab('sources'));

    function setSourceFilter(filter) {
        activeSourceFilter = filter;
        document.querySelectorAll('.source-filter-btn').forEach((btn) => {
            btn.classList.toggle('active', btn.dataset.filter === filter);
        });
        renderSources();
    }

    document.querySelectorAll('.source-filter-btn').forEach((btn) => {
        btn.addEventListener('click', () => setSourceFilter(btn.dataset.filter));
    });

    sourcesSearch.addEventListener('input', renderSources);

    function resolvePaperUrl(arxivId) {
        if (!arxivId) return '#';
        if (/^https?:\/\//i.test(arxivId)) return safeUrl(arxivId);
        return `https://arxiv.org/abs/${encodeURIComponent(arxivId)}`;
    }

    function renderSources() {
        sourcesList.innerHTML = '';
        const q = sourcesSearch.value.trim().toLowerCase();

        const items = [];
        if (activeSourceFilter === 'all' || activeSourceFilter === 'web') {
            currentSources.web.forEach((w) => {
                items.push({ kind: 'web', data: w });
            });
        }
        if (activeSourceFilter === 'all' || activeSourceFilter === 'papers') {
            currentSources.papers.forEach((p) => {
                items.push({ kind: 'paper', data: p });
            });
        }

        const filtered = items.filter(({ kind, data }) => {
            if (!q) return true;
            if (kind === 'web') {
                return `${data.title || ''} ${data.url || ''} ${data.snippet || ''} ${data.query || ''}`
                    .toLowerCase()
                    .includes(q);
            }
            const findings = Array.isArray(data.key_findings) ? data.key_findings.join(' ') : '';
            return `${data.title || ''} ${data.arxiv_id || ''} ${data.summary || ''} ${findings}`
                .toLowerCase()
                .includes(q);
        });

        sourcesEmpty.classList.toggle('hidden', filtered.length > 0);

        filtered.forEach(({ kind, data }) => {
            const card = document.createElement('article');
            card.className = 'source-card';

            const topRow = document.createElement('div');
            topRow.className = 'source-card__top';

            const badge = document.createElement('span');
            badge.className = kind === 'web' ? 'source-badge source-badge--web' : 'source-badge source-badge--paper';
            badge.textContent = kind === 'web' ? '🌐 Web' : '📄 arXiv Paper';
            topRow.appendChild(badge);

            if (kind === 'web' && typeof data.relevance_score === 'number') {
                const score = document.createElement('span');
                score.className = 'source-meta-pill';
                score.textContent = `Score: ${data.relevance_score.toFixed(2)}`;
                topRow.appendChild(score);
            } else if (kind === 'paper' && data.published) {
                const pub = document.createElement('span');
                pub.className = 'source-meta-pill';
                pub.textContent = data.published;
                topRow.appendChild(pub);
            }

            const titleLink = document.createElement('a');
            titleLink.className = 'source-card__title';
            titleLink.target = '_blank';
            titleLink.rel = 'noopener noreferrer';
            titleLink.href = kind === 'web' ? safeUrl(data.url || '') : resolvePaperUrl(data.arxiv_id || '');
            titleLink.textContent = data.title || (kind === 'web' ? data.url : data.arxiv_id) || 'Untitled source';

            const subEl = document.createElement('div');
            subEl.className = 'source-card__url';
            subEl.textContent = kind === 'web' ? (data.url || '') : (data.arxiv_id || '');

            const desc = document.createElement('p');
            desc.className = 'source-card__desc';
            desc.textContent = kind === 'web' ? (data.snippet || '') : (data.summary || '');

            card.append(topRow, titleLink, subEl, desc);

            if (kind === 'paper' && Array.isArray(data.key_findings) && data.key_findings.length > 0) {
                const ul = document.createElement('ul');
                ul.className = 'source-card__findings';
                data.key_findings.forEach((f) => {
                    const li = document.createElement('li');
                    li.textContent = String(f);
                    ul.appendChild(li);
                });
                card.appendChild(ul);
            }

            sourcesList.appendChild(card);
        });
    }

    // ── Safe markdown renderer ────────────────────────────────────
    function escapeHtml(str) {
        return str
            .replace(/&/g, '&amp;')
            .replace(/</g, '&lt;')
            .replace(/>/g, '&gt;')
            .replace(/"/g, '&quot;')
            .replace(/'/g, '&#39;');
    }

    function safeUrl(rawUrl) {
        try {
            const decoded = rawUrl.replace(/&amp;/g, '&');
            const parsed = new URL(decoded, window.location.origin);
            return ['http:', 'https:'].includes(parsed.protocol) ? parsed.href : '#';
        } catch {
            return '#';
        }
    }

    function renderMarkdown(md) {
        if (!md) return '<p>No report content.</p>';
        if (window.marked && window.DOMPurify) {
            return window.DOMPurify.sanitize(window.marked.parse(md));
        }
        // Offline fallback: escape HTML first, then format basic markdown
        const escaped = escapeHtml(md);
        const html = escaped
            .replace(/^### (.*$)/gm, '<h3>$1</h3>')
            .replace(/^## (.*$)/gm, '<h2>$1</h2>')
            .replace(/^# (.*$)/gm, '<h1>$1</h1>')
            .replace(/\*\*\*(.*?)\*\*\*/g, '<strong><em>$1</em></strong>')
            .replace(/\*\*(.*?)\*\*/g, '<strong>$1</strong>')
            .replace(/\*(.*?)\*/g, '<em>$1</em>')
            .replace(/\[([^\]]+)\]\(([^)]+)\)/g, (_, text, url) =>
                `<a href="${escapeHtml(safeUrl(url))}" target="_blank" rel="noopener noreferrer">${text}</a>`)
            .replace(/^\s*[-*] (.*$)/gm, '<li>$1</li>')
            .replace(/`([^`]+)`/g, '<code>$1</code>')
            .replace(/^---$/gm, '<hr>');
        return `<p>${html.replace(/\n\n+/g, '</p><p>')}</p>`;
    }

    function enhanceReportContent() {
        reportContent.querySelectorAll('a').forEach((link) => {
            const rawHref = link.getAttribute('href') || '';
            if (!rawHref.startsWith('#')) {
                link.setAttribute('href', safeUrl(rawHref));
                link.setAttribute('target', '_blank');
                link.setAttribute('rel', 'noopener noreferrer');
            }
        });

        reportContent.querySelectorAll('pre').forEach((pre) => {
            const btn = document.createElement('button');
            btn.type = 'button';
            btn.className = 'code-copy-btn';
            btn.textContent = 'Copy';
            btn.addEventListener('click', async () => {
                const codeText = pre.querySelector('code')?.textContent || pre.textContent || '';
                try {
                    await navigator.clipboard.writeText(codeText);
                    btn.textContent = 'Copied!';
                    setTimeout(() => { btn.textContent = 'Copy'; }, 1800);
                } catch {
                    showToast('Clipboard copy failed.', 'error');
                }
            });
            pre.appendChild(btn);
        });
    }

    // ── Table of Contents ─────────────────────────────────────────
    function slugify(text) {
        return text
            .toLowerCase()
            .trim()
            .replace(/[^\w\s-]/g, '')
            .replace(/\s+/g, '-')
            .slice(0, 60) || 'section';
    }

    function buildTableOfContents() {
        if (tocObserver) {
            tocObserver.disconnect();
            tocObserver = null;
        }
        tocNav.innerHTML = '';
        tocMobileNav.innerHTML = '';

        const headings = Array.from(reportContent.querySelectorAll('h2, h3'));
        if (headings.length < 2) {
            tocSidebar.classList.add('hidden');
            tocMobile.classList.add('hidden');
            return;
        }

        const usedIds = new Set();
        const links = [];

        headings.forEach((heading) => {
            const baseId = slugify(heading.textContent);
            let id = baseId;
            let counter = 2;
            while (usedIds.has(id)) {
                id = `${baseId}-${counter++}`;
            }
            usedIds.add(id);
            heading.id = id;

            const isSub = heading.tagName === 'H3';
            [tocNav, tocMobileNav].forEach((container) => {
                const a = document.createElement('a');
                a.href = `#${id}`;
                a.textContent = heading.textContent;
                a.className = isSub ? 'toc-link toc-link--sub' : 'toc-link';
                a.dataset.targetId = id;
                a.addEventListener('click', (e) => {
                    e.preventDefault();
                    heading.scrollIntoView({ behavior: 'smooth', block: 'start' });
                    if (container === tocMobileNav) {
                        tocMobile.open = false;
                    }
                });
                container.appendChild(a);
                if (container === tocNav) links.push(a);
            });
        });

        tocSidebar.classList.remove('hidden');
        tocMobile.classList.remove('hidden');

        if ('IntersectionObserver' in window) {
            tocObserver = new IntersectionObserver((entries) => {
                const visible = entries.find((entry) => entry.isIntersecting);
                if (!visible) return;
                const activeId = visible.target.id;
                links.forEach((l) => {
                    l.classList.toggle('active', l.dataset.targetId === activeId);
                });
            }, { rootMargin: '-15% 0px -70% 0px' });

            headings.forEach((h) => tocObserver.observe(h));
        }
    }

    // ── Report actions (Copy, Download, Print) ────────────────────
    copyMdBtn.addEventListener('click', async () => {
        if (!currentReportMarkdown) return;
        try {
            await navigator.clipboard.writeText(currentReportMarkdown);
            copyMdBtn.textContent = '✓ Copied!';
            showToast('Markdown copied to clipboard.', 'success', 2500);
            setTimeout(() => { copyMdBtn.textContent = '📋 Copy Markdown'; }, 2000);
        } catch {
            showToast('Could not access clipboard.', 'error');
        }
    });

    downloadBtn.addEventListener('click', async () => {
        if (!currentJobId) return;
        try {
            const res = await fetch(`${API_BASE}/research/${currentJobId}/export`, { method: 'POST' });
            if (!res.ok) {
                const errData = await res.json().catch(() => ({}));
                throw new Error(errData.detail || `Export failed (${res.status})`);
            }
            const blob = await res.blob();
            const url = URL.createObjectURL(blob);
            const a = document.createElement('a');
            a.href = url;
            a.download = `report_${currentJobId.slice(0, 8)}.md`;
            a.click();
            URL.revokeObjectURL(url);
            showToast('Report downloaded.', 'success', 2500);
        } catch (err) {
            showToast(`Download failed: ${err.message}`, 'error');
        }
    });

    printBtn.addEventListener('click', () => {
        setActiveTab('report');
        window.print();
    });

    // ── Back to top ───────────────────────────────────────────────
    window.addEventListener('scroll', () => {
        backToTopBtn.classList.toggle('hidden', window.scrollY < 320);
    }, { passive: true });

    backToTopBtn.addEventListener('click', () => {
        window.scrollTo({ top: 0, behavior: 'smooth' });
    });

    // ── Return to input / Retry / Cancel ──────────────────────────
    function returnToInput(clearTopic) {
        if (eventSource) {
            eventSource.close();
            eventSource = null;
        }
        stopTimer();
        progressSection.classList.add('hidden');
        reportSection.classList.add('hidden');
        inputSection.classList.remove('hidden');

        if (clearTopic) {
            topicInput.value = '';
            updateCharCounter();
        }
        clearInputError();
        topicInput.focus();
        currentJobId = null;
        currentReportMarkdown = '';
        currentSources = { web: [], papers: [] };
        syncUrlJob(null);
        renderHistory();
    }

    cancelProgressBtn.addEventListener('click', () => returnToInput(false));
    retryBtn.addEventListener('click', () => {
        const retryTopic = (activeJobTopic || topicInput.value || '').trim();
        if (!retryTopic) {
            returnToInput(false);
            return;
        }
        topicInput.value = retryTopic;
        updateCharCounter();
        setDepth(activeJobDepth || currentDepth);
        startResearch();
    });
    newResearchBtn.addEventListener('click', () => returnToInput(true));

    // ── Initialization ────────────────────────────────────────────
    syncThemeUI();
    updateCharCounter();
    renderHistory();
    fetchServerHistory();

    const initialJobId = new URLSearchParams(window.location.search).get('job');
    if (initialJobId) {
        const matched = loadHistory().find((h) => h.jobId === initialJobId) || null;
        openJob(initialJobId, matched);
    }
})();
