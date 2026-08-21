/**
 * VocalShield AI — SecOps Admin Dashboard Logic
 */

document.addEventListener('DOMContentLoaded', () => {
  initTabs();
  initAutoRefresh();
  initFlaggedManager();
  initSandbox();
  loadModelStatus();
});

/* Tab Switching */
function initTabs() {
  const tabs = document.querySelectorAll('.nav-tab');
  tabs.forEach(tab => {
    tab.addEventListener('click', () => {
      tabs.forEach(t => t.classList.remove('active'));
      document.querySelectorAll('.tab-pane').forEach(p => p.classList.remove('active'));

      tab.classList.add('active');
      const target = document.getElementById(tab.dataset.target);
      if (target) target.classList.add('active');
    });
  });
}

/* Real-Time Telemetry Polling */
function initAutoRefresh() {
  refreshTelemetry();
  setInterval(refreshTelemetry, 3000);
}

async function refreshTelemetry() {
  try {
    const [statsRes, eventsRes] = await Promise.all([
      fetch('/api/v1/threats/stats'),
      fetch('/api/v1/threats/events?limit=25')
    ]);

    if (statsRes.ok) {
      const stats = await statsRes.json();
      renderStats(stats);
    }

    if (eventsRes.ok) {
      const eventsData = await eventsRes.json();
      renderEvents(eventsData.events);
    }
  } catch (err) {
    console.error('Failed to poll telemetry:', err);
  }
}

function renderStats(stats) {
  document.getElementById('stat-total-scans').textContent = stats.total_scans.toLocaleString();
  document.getElementById('stat-deepfake-rate').textContent = `${stats.deepfake_detection_rate_pct}%`;
  document.getElementById('stat-spoofs-blocked').textContent = stats.high_risk_spoofs_blocked.toLocaleString();
  document.getElementById('stat-avg-trust').textContent = `${stats.avg_human_trust_score}%`;
  document.getElementById('stat-p95-latency').textContent = `${stats.p95_processing_latency_ms}ms`;
}

function renderEvents(events) {
  const tbody = document.getElementById('events-tbody');
  if (!tbody) return;

  if (events.length === 0) {
    tbody.innerHTML = '<tr><td colspan="7" style="text-align:center; color:#64748b; padding: 2rem;">No detection events recorded yet. Try the Interactive Sandbox!</td></tr>';
    return;
  }

  tbody.innerHTML = events.map(evt => {
    const date = new Date(evt.timestamp).toLocaleTimeString();
    const badgeClass = getBadgeClass(evt.threat_level);
    const indicators = evt.threat_indicators && evt.threat_indicators.length > 0
      ? evt.threat_indicators.map(i => `<span style="font-size:0.7rem; background:rgba(255,255,255,0.06); padding:2px 6px; border-radius:4px; margin-right:4px;">${i}</span>`).join('')
      : '<span style="color:#64748b;">—</span>';

    return `
      <tr>
        <td style="font-family:var(--font-mono); color:#94a3b8;">${evt.event_id.slice(0, 10)}...</td>
        <td style="font-family:var(--font-mono); color:#64748b;">${date}</td>
        <td><span style="text-transform:capitalize; font-weight:600; color:#38bdf8;">${evt.modality}</span></td>
        <td>
          <span class="badge ${badgeClass}">${evt.threat_level.replace(/_/g, ' ')}</span>
        </td>
        <td style="font-weight:700; color:${evt.human_trust_score >= 80 ? '#10b981' : (evt.human_trust_score < 45 ? '#ef4444' : '#f59e0b')}">
          ${evt.human_trust_score}%
        </td>
        <td>${indicators}</td>
        <td style="font-family:var(--font-mono); color:#a5f3fc;">${evt.processing_latency_ms}ms</td>
      </tr>
    `;
  }).join('');
}

function getBadgeClass(level) {
  switch (level) {
    case 'VERIFIED_HUMAN': return 'badge-human';
    case 'SUSPICIOUS_LOW_CONFIDENCE': return 'badge-suspicious';
    case 'AI_GENERATED_THREAT': return 'badge-ai';
    case 'HIGH_RISK_SPOOF': return 'badge-spoof';
    default: return 'badge-human';
  }
}

/* Flagged Numbers Manager */
function initFlaggedManager() {
  loadFlaggedNumbers();

  const flagForm = document.getElementById('flag-form');
  if (flagForm) {
    flagForm.addEventListener('submit', async (e) => {
      e.preventDefault();
      const phoneInput = document.getElementById('flag-phone-input');
      const reasonInput = document.getElementById('flag-reason-input');

      const payload = {
        phone_number: phoneInput.value.trim(),
        reason: reasonInput.value.trim(),
        threat_level: 'HIGH_RISK_SPOOF',
        reporter_id: 'secops_dashboard'
      };

      try {
        const res = await fetch('/api/v1/threats/flagged', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(payload)
        });

        if (res.ok) {
          phoneInput.value = '';
          reasonInput.value = '';
          loadFlaggedNumbers();
        }
      } catch (err) {
        console.error('Failed to flag number:', err);
      }
    });
  }
}

async function loadFlaggedNumbers() {
  const tbody = document.getElementById('flagged-tbody');
  if (!tbody) return;

  try {
    const res = await fetch('/api/v1/threats/flagged');
    if (res.ok) {
      const data = await res.json();
      if (data.flagged_numbers.length === 0) {
        tbody.innerHTML = '<tr><td colspan="5" style="text-align:center; color:#64748b; padding:2rem;">No scam phone numbers currently flagged.</td></tr>';
        return;
      }

      tbody.innerHTML = data.flagged_numbers.map(n => `
        <tr>
          <td style="font-family:var(--font-mono); font-weight:700; color:#f8fafc;">${n.phone_number}</td>
          <td><span class="badge badge-spoof">${n.threat_level}</span></td>
          <td style="color:#cbd5e1;">${n.reason}</td>
          <td style="font-family:var(--font-mono); color:#f59e0b; font-weight:700;">${n.incident_count}</td>
          <td>
            <button class="btn btn-danger" style="padding:0.3rem 0.6rem; font-size:0.75rem;" onclick="unflagNumber('${n.phone_number}')">
              Unflag
            </button>
          </td>
        </tr>
      `).join('');
    }
  } catch (err) {
    console.error('Failed to load flagged numbers:', err);
  }
}

window.unflagNumber = async function(phone) {
  try {
    const res = await fetch(`/api/v1/threats/flagged/${encodeURIComponent(phone)}`, { method: 'DELETE' });
    if (res.ok) {
      loadFlaggedNumbers();
    }
  } catch (err) {
    console.error('Failed to unflag number:', err);
  }
};

/* Interactive Sandbox */
function initSandbox() {
  const form = document.getElementById('sandbox-form');
  const audioInput = document.getElementById('sandbox-audio-file');
  const imageInput = document.getElementById('sandbox-image-file');
  const resultCard = document.getElementById('sandbox-result-card');

  const audioZone = document.getElementById('sandbox-audio-zone');
  const audioPlaceholder = document.getElementById('sandbox-audio-placeholder');
  const audioPreview = document.getElementById('sandbox-audio-preview');
  const audioFilename = document.getElementById('sandbox-audio-filename');
  const audioPlayBtn = document.getElementById('sandbox-audio-play-btn');
  const audioPlayIcon = document.getElementById('sandbox-audio-play-icon');
  const audioElement = document.getElementById('sandbox-audio-element');
  const audioDuration = document.getElementById('sandbox-audio-duration');
  const audioRemoveBtn = document.getElementById('sandbox-audio-remove-btn');

  const imageZone = document.getElementById('sandbox-image-zone');
  const imagePlaceholder = document.getElementById('sandbox-image-placeholder');
  const imagePreview = document.getElementById('sandbox-image-preview');
  const imageFilename = document.getElementById('sandbox-image-filename');
  const imageDisplay = document.getElementById('sandbox-image-display');
  const imageRemoveBtn = document.getElementById('sandbox-image-remove-btn');

  if (!form) return;

  let currentAudioUrl = null;
  let currentImageUrl = null;

  function formatTime(seconds) {
    if (isNaN(seconds) || !isFinite(seconds)) return '0:00';
    const mins = Math.floor(seconds / 60);
    const secs = Math.floor(seconds % 60);
    return `${mins}:${secs < 10 ? '0' : ''}${secs}`;
  }

  // --- AUDIO UPLOAD & PLAYBACK HANDLING ---
  function handleAudioFile(file) {
    if (!file) return;
    if (currentAudioUrl) {
      URL.revokeObjectURL(currentAudioUrl);
    }
    currentAudioUrl = URL.createObjectURL(file);
    audioElement.src = currentAudioUrl;
    audioFilename.textContent = file.name;
    audioFilename.title = file.name;
    audioDuration.textContent = '0:00';

    audioPlayBtn.classList.remove('playing');
    audioPlayIcon.textContent = '▶';

    if (audioPlaceholder) audioPlaceholder.style.display = 'none';
    if (audioPreview) audioPreview.style.display = 'flex';
    if (audioZone) audioZone.classList.add('has-file');
  }

  function resetAudio() {
    if (currentAudioUrl) {
      URL.revokeObjectURL(currentAudioUrl);
      currentAudioUrl = null;
    }
    if (audioElement) {
      audioElement.pause();
      audioElement.src = '';
    }
    if (audioInput) audioInput.value = '';
    if (audioPlayBtn) audioPlayBtn.classList.remove('playing');
    if (audioPlayIcon) audioPlayIcon.textContent = '▶';
    if (audioDuration) audioDuration.textContent = '0:00 / 0:00';
    if (audioPlaceholder) audioPlaceholder.style.display = 'flex';
    if (audioPreview) audioPreview.style.display = 'none';
    if (audioZone) audioZone.classList.remove('has-file');
  }

  if (audioZone && audioInput) {
    audioZone.addEventListener('click', (e) => {
      if (e.target.closest('#sandbox-audio-play-btn') || e.target.closest('#sandbox-audio-remove-btn')) {
        return;
      }
      audioInput.click();
    });

    audioInput.addEventListener('change', () => {
      if (audioInput.files && audioInput.files[0]) {
        handleAudioFile(audioInput.files[0]);
      }
    });
  }

  if (audioPlayBtn && audioElement) {
    audioPlayBtn.addEventListener('click', (e) => {
      e.stopPropagation();
      if (!audioElement.src) return;

      if (audioElement.paused) {
        audioElement.play().then(() => {
          audioPlayBtn.classList.add('playing');
          audioPlayIcon.textContent = '⏸';
        }).catch(err => console.error('Audio playback error:', err));
      } else {
        audioElement.pause();
        audioPlayBtn.classList.remove('playing');
        audioPlayIcon.textContent = '▶';
      }
    });

    audioElement.addEventListener('loadedmetadata', () => {
      if (audioDuration) {
        audioDuration.textContent = `0:00 / ${formatTime(audioElement.duration)}`;
      }
    });

    audioElement.addEventListener('timeupdate', () => {
      if (audioDuration) {
        audioDuration.textContent = `${formatTime(audioElement.currentTime)} / ${formatTime(audioElement.duration)}`;
      }
    });

    audioElement.addEventListener('ended', () => {
      if (audioPlayBtn) audioPlayBtn.classList.remove('playing');
      if (audioPlayIcon) audioPlayIcon.textContent = '▶';
      if (audioDuration) {
        audioDuration.textContent = `0:00 / ${formatTime(audioElement.duration)}`;
      }
    });
  }

  if (audioRemoveBtn) {
    audioRemoveBtn.addEventListener('click', (e) => {
      e.stopPropagation();
      resetAudio();
    });
  }

  // --- IMAGE UPLOAD & PREVIEW HANDLING ---
  function handleImageFile(file) {
    if (!file) return;
    if (currentImageUrl) {
      URL.revokeObjectURL(currentImageUrl);
    }
    currentImageUrl = URL.createObjectURL(file);
    if (imageDisplay) imageDisplay.src = currentImageUrl;
    if (imageFilename) {
      imageFilename.textContent = file.name;
      imageFilename.title = file.name;
    }

    if (imagePlaceholder) imagePlaceholder.style.display = 'none';
    if (imagePreview) imagePreview.style.display = 'flex';
    if (imageZone) imageZone.classList.add('has-file');
  }

  function resetImage() {
    if (currentImageUrl) {
      URL.revokeObjectURL(currentImageUrl);
      currentImageUrl = null;
    }
    if (imageDisplay) imageDisplay.src = '';
    if (imageInput) imageInput.value = '';
    if (imagePlaceholder) imagePlaceholder.style.display = 'flex';
    if (imagePreview) imagePreview.style.display = 'none';
    if (imageZone) imageZone.classList.remove('has-file');
  }

  if (imageZone && imageInput) {
    imageZone.addEventListener('click', (e) => {
      if (e.target.closest('#sandbox-image-remove-btn')) {
        return;
      }
      imageInput.click();
    });

    imageInput.addEventListener('change', () => {
      if (imageInput.files && imageInput.files[0]) {
        handleImageFile(imageInput.files[0]);
      }
    });
  }

  if (imageRemoveBtn) {
    imageRemoveBtn.addEventListener('click', (e) => {
      e.stopPropagation();
      resetImage();
    });
  }

  // --- DRAG & DROP FOR BOTH ZONES ---
  if (audioZone) {
    audioZone.addEventListener('dragover', (e) => {
      e.preventDefault();
      e.stopPropagation();
      audioZone.classList.add('dragover');
    });

    audioZone.addEventListener('dragleave', (e) => {
      e.preventDefault();
      e.stopPropagation();
      audioZone.classList.remove('dragover');
    });

    audioZone.addEventListener('drop', (e) => {
      e.preventDefault();
      e.stopPropagation();
      audioZone.classList.remove('dragover');
      if (e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0]) {
        const file = e.dataTransfer.files[0];
        if (file.type.startsWith('audio/') || /\.(wav|mp3|ogg|flac|m4a|aac)$/i.test(file.name)) {
          audioInput.files = e.dataTransfer.files;
          handleAudioFile(file);
        } else {
          alert('Please upload a valid audio file (WAV, MP3, OGG, FLAC).');
        }
      }
    });
  }

  if (imageZone) {
    imageZone.addEventListener('dragover', (e) => {
      e.preventDefault();
      e.stopPropagation();
      imageZone.classList.add('dragover');
    });

    imageZone.addEventListener('dragleave', (e) => {
      e.preventDefault();
      e.stopPropagation();
      imageZone.classList.remove('dragover');
    });

    imageZone.addEventListener('drop', (e) => {
      e.preventDefault();
      e.stopPropagation();
      imageZone.classList.remove('dragover');
      if (e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0]) {
        const file = e.dataTransfer.files[0];
        if (file.type.startsWith('image/') || /\.(jpg|jpeg|png|webp|bmp|gif)$/i.test(file.name)) {
          imageInput.files = e.dataTransfer.files;
          handleImageFile(file);
        } else {
          alert('Please upload a valid image file (JPEG, PNG, WebP).');
        }
      }
    });
  }

  // Form submission
  form.addEventListener('submit', async (e) => {
    e.preventDefault();

    if (!audioInput.files[0] && !imageInput.files[0]) {
      alert('Please select at least an audio file or an image file to analyze.');
      return;
    }

    const formData = new FormData();
    if (audioInput.files[0]) formData.append('audio_file', audioInput.files[0]);
    if (imageInput.files[0]) formData.append('image_file', imageInput.files[0]);

    const submitBtn = document.getElementById('sandbox-submit-btn');
    submitBtn.disabled = true;
    submitBtn.textContent = 'Analyzing Stream...';

    try {
      const res = await fetch('/api/v1/analyze/multimodal', {
        method: 'POST',
        body: formData
      });

      if (res.ok) {
        const data = await res.json();
        renderSandboxResult(data);
        resultCard.style.display = 'block';
        refreshTelemetry();
      } else {
        const err = await res.json();
        alert(`Analysis Error: ${err.detail || 'Failed to process media'}`);
      }
    } catch (err) {
      console.error('Sandbox failed:', err);
    } finally {
      submitBtn.disabled = false;
      submitBtn.textContent = 'Run Multi-Modal Threat Scan';
    }
  });
}

function renderSandboxResult(data) {
  document.getElementById('res-trust-score').textContent = `${data.human_trust_score}%`;
  document.getElementById('res-threat-score').textContent = `${data.synthetic_threat_score}%`;
  document.getElementById('res-latency').textContent = `${data.processing_latency_ms}ms`;

  const badgeEl = document.getElementById('res-threat-badge');
  badgeEl.className = `badge ${getBadgeClass(data.threat_level)}`;
  badgeEl.textContent = data.threat_level.replace(/_/g, ' ');

  // Threat Indicators
  const indEl = document.getElementById('res-indicators');
  if (data.threat_indicators && data.threat_indicators.length > 0) {
    indEl.innerHTML = data.threat_indicators.map(i => `<div style="background:rgba(239,68,68,0.1); border:1px solid rgba(239,68,68,0.3); color:#fca5a5; padding:4px 8px; border-radius:6px; margin-bottom:4px; font-size:0.75rem;">⚠️ ${i}</div>`).join('');
  } else {
    indEl.innerHTML = '<div style="color:#10b981; font-size:0.85rem;">✓ No synthetic artifacts detected (All biological invariants verified)</div>';
  }

  // Anomaly Heatmap
  const heatmapContainer = document.getElementById('res-heatmap-container');
  const heatmapEl = document.getElementById('res-heatmap-grid');
  if (data.anomaly_heatmap_grid && data.anomaly_heatmap_grid.length > 0) {
    heatmapContainer.style.display = 'block';
    heatmapEl.innerHTML = '';
    data.anomaly_heatmap_grid.forEach(row => {
      row.forEach(val => {
        const cell = document.createElement('div');
        cell.className = 'heatmap-cell';
        // Color scale: 0.0 (blue) to 1.0 (red)
        const intensity = Math.min(Math.max(val, 0), 1);
        const r = Math.round(intensity * 239);
        const g = Math.round((1 - intensity) * 185);
        const b = Math.round((1 - intensity) * 212);
        cell.style.backgroundColor = `rgb(${r}, ${g}, ${b})`;
        cell.title = `Activation: ${val.toFixed(3)}`;
        heatmapEl.appendChild(cell);
      });
    });
  } else {
    heatmapContainer.style.display = 'none';
  }
}

/* System Model Status */
async function loadModelStatus() {
  try {
    const res = await fetch('/api/v1/models/status');
    if (res.ok) {
      const data = await res.json();
      const container = document.getElementById('models-container');
      if (!container) return;

      container.innerHTML = Object.entries(data.models_loaded).map(([name, info]) => `
        <div style="background:rgba(7,10,19,0.7); border:1px solid var(--border-subtle); border-radius:12px; padding:1.25rem; margin-bottom:1rem;">
          <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:0.5rem;">
            <h4 style="font-family:var(--font-display); color:#fff; font-size:1.05rem;">${name.replace(/_/g, ' ').toUpperCase()}</h4>
            <span class="badge badge-human">ONLINE</span>
          </div>
          <p style="font-family:var(--font-mono); font-size:0.8rem; color:#94a3b8;">
            Architecture: <strong style="color:#a5f3fc;">${info.architecture || info.modalities}</strong>
            ${info.parameters ? ` | Parameters: <strong style="color:#a5f3fc;">${info.parameters.toLocaleString()}</strong>` : ''}
            ${info.device ? ` | Device: <strong style="color:#a5f3fc;">${info.device}</strong>` : ''}
          </p>
        </div>
      `).join('');
    }
  } catch (err) {
    console.error('Failed to load model status:', err);
  }
}
