// predict.js - Prediction form logic

// Tab switching
document.addEventListener('DOMContentLoaded', () => {
  const tabBtns = document.querySelectorAll('.tab-btn');
  const tabContents = document.querySelectorAll('.tab-content');

  tabBtns.forEach(btn => {
    btn.addEventListener('click', () => {
      tabBtns.forEach(b => b.classList.remove('active'));
      tabContents.forEach(c => c.classList.remove('active'));
      btn.classList.add('active');
      document.getElementById(btn.dataset.tab + '-tab').classList.add('active');
    });
  });

  // Batch prediction logic
  const fileInput = document.getElementById('file-input');
  const uploadArea = document.getElementById('upload-area');
  const btnBatchPredict = document.getElementById('btn-batch-predict');
  let selectedFile = null;

  uploadArea.addEventListener('click', () => fileInput.click());
  uploadArea.addEventListener('dragover', (e) => {
    e.preventDefault();
    uploadArea.classList.add('dragover');
  });
  uploadArea.addEventListener('dragleave', () => uploadArea.classList.remove('dragover'));
  uploadArea.addEventListener('drop', (e) => {
    e.preventDefault();
    uploadArea.classList.remove('dragover');
    const files = e.dataTransfer.files;
    if (files.length > 0) handleFileSelect(files[0]);
  });

  fileInput.addEventListener('change', (e) => {
    if (e.target.files.length > 0) handleFileSelect(e.target.files[0]);
  });

  function handleFileSelect(file) {
    if (!file.name.endsWith('.csv')) {
      alert('Please select a CSV file.');
      return;
    }
    selectedFile = file;
    uploadArea.innerHTML = `
      <div class="upload-icon">✅</div>
      <p>${file.name} selected</p>
      <button class="btn btn-ghost btn-sm" onclick="resetFile()">Change File</button>
    `;
    btnBatchPredict.disabled = false;
  }

  window.resetFile = () => {
    selectedFile = null;
    uploadArea.innerHTML = `
      <div class="upload-icon">📁</div>
      <p>Drag & drop your CSV file here or <label for="file-input" class="upload-link">browse</label></p>
      <input type="file" id="file-input" accept=".csv" hidden/>
    `;
    btnBatchPredict.disabled = true;
  };

  btnBatchPredict.addEventListener('click', async () => {
    if (!selectedFile) return;

    const formData = new FormData();
    formData.append('file', selectedFile);

    btnBatchPredict.textContent = 'Processing...';
    btnBatchPredict.disabled = true;

    try {
      const response = await fetch('/api/batch-predict-csv', {
        method: 'POST',
        body: formData
      });

      const data = await response.json();
      if (response.ok) {
        displayBatchResults(data.results);
      } else {
        alert('Error: ' + data.error);
      }
    } catch (error) {
      alert('Error processing batch: ' + error.message);
    } finally {
      btnBatchPredict.textContent = 'Process Batch';
      btnBatchPredict.disabled = false;
    }
  });

  function displayBatchResults(results) {
    document.getElementById('batch-results').classList.remove('hidden');

    const total = results.length;
    const high = results.filter(r => r.risk === 'High').length;
    const medium = results.filter(r => r.risk === 'Medium').length;
    const low = results.filter(r => r.risk === 'Low').length;

    document.getElementById('batch-total').textContent = total;
    document.getElementById('batch-high').textContent = high;
    document.getElementById('batch-medium').textContent = medium;
    document.getElementById('batch-low').textContent = low;

    const tbody = document.getElementById('batch-tbody');
    tbody.innerHTML = '';
    results.forEach(r => {
      const row = document.createElement('tr');
      row.innerHTML = `
        <td>${r.id}</td>
        <td>${r.churn_probability}%</td>
        <td><span class="risk-badge risk-${r.risk.toLowerCase()}">${r.risk}</span></td>
        <td>${r.prediction ? 'Will Churn' : 'Will Stay'}</td>
      `;
      tbody.appendChild(row);
    });

    // Export functionality
    document.getElementById('btn-export-csv').addEventListener('click', () => {
      const csv = 'ID,Churn Probability,Risk,Prediction\n' +
        results.map(r => `${r.id},${r.churn_probability},${r.risk},${r.prediction ? 'Will Churn' : 'Will Stay'}`).join('\n');
      const blob = new Blob([csv], { type: 'text/csv' });
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = 'batch_predictions.csv';
      a.click();
    });
  }

  window.resetBatch = () => {
    document.getElementById('batch-results').classList.add('hidden');
    resetFile();
  };
});

const DEMO_DATA = {
  Gender: 'Male',
  Age: '24',
  Tenure: '3',
  'Usage Frequency': '2',
  'Support Calls': '8',
  'Payment Delay': '16',
  'Subscription Type': 'Basic',
  'Contract Length': '3',
  'Total Spend': '140.00',
  'Last Interaction': '25'
};

const DEMO_RETAINED = {
  Gender: 'Female',
  Age: '39',
  Tenure: '26',
  'Usage Frequency': '18',
  'Support Calls': '1',
  'Payment Delay': '0',
  'Subscription Type': 'Premium',
  'Contract Length': '24',
  'Total Spend': '2450.00',
  'Last Interaction': '2'
};

function fillForm(data) {
  Object.entries(data).forEach(([k, v]) => {
    const el = document.getElementById(k) || document.querySelector(`[name="${k}"]`);
    if (el) el.value = v;
  });
}

function getFormData() {
  const form = document.getElementById('predict-form');
  const data = {};
  new FormData(form).forEach((v, k) => { data[k] = v; });
  return data;
}

function resetResult() {
  document.getElementById('result-placeholder').classList.remove('hidden');
  document.getElementById('result-content').classList.add('hidden');
}

function setGauge(pct) {
  const arc = document.getElementById('gauge-arc');
  const needle = document.getElementById('gauge-needle');
  const label = document.getElementById('gauge-pct');
  const circumference = 251;
  const offset = circumference - (circumference * pct / 100);
  const color = pct < 30 ? '#22c55e' : pct < 60 ? '#f59e0b' : '#ef4444';

  arc.style.strokeDashoffset = circumference;
  arc.style.stroke = color;
  label.style.color = color;

  setTimeout(() => {
    arc.style.transition = 'stroke-dashoffset 1.2s ease';
    arc.style.strokeDashoffset = offset;
  }, 100);

  // Needle
  const angle = -90 + (pct / 100) * 180;
  const rad = (angle * Math.PI) / 180;
  const x2 = 100 + 65 * Math.cos(rad);
  const y2 = 100 + 65 * Math.sin(rad);
  setTimeout(() => {
    needle.style.transition = 'all 1.2s ease';
    needle.setAttribute('x2', x2.toFixed(1));
    needle.setAttribute('y2', y2.toFixed(1));
  }, 100);

  // Counter
  let cur = 0;
  const timer = setInterval(() => {
    cur = Math.min(cur + pct / 60, pct);
    label.textContent = cur.toFixed(1) + '%';
    if (cur >= pct) { clearInterval(timer); label.textContent = pct.toFixed(1) + '%'; }
  }, 20);
}

function showResult(data) {
  document.getElementById('result-placeholder').classList.add('hidden');
  const rc = document.getElementById('result-content');
  rc.classList.remove('hidden');

  const pct = data.churn_probability;
  setGauge(pct);

  // Risk badge
  const icons = { Low: '🟢', Medium: '🟡', High: '🔴' };
  const descs = {
    Low: 'Customer is likely to stay',
    Medium: 'Customer may be at risk — monitor closely',
    High: 'Immediate retention action needed!'
  };
  document.getElementById('risk-icon').textContent = icons[data.risk_level] || '⚪';
  document.getElementById('risk-label').textContent = data.risk_level + ' Risk — ' + data.label;
  document.getElementById('risk-label').style.color = data.risk_color;
  document.getElementById('risk-desc').textContent = descs[data.risk_level] || '';

  // Probability bars
  document.getElementById('prob-stay').textContent = data.no_churn_probability.toFixed(1) + '%';
  document.getElementById('prob-churn').textContent = data.churn_probability.toFixed(1) + '%';
  setTimeout(() => {
    document.getElementById('bar-stay').style.width = data.no_churn_probability + '%';
    document.getElementById('bar-churn').style.width = data.churn_probability + '%';
  }, 300);

  // Top factors
  const fl = document.getElementById('factors-list');
  if (data.top_factors && data.top_factors.length > 0) {
    document.getElementById('factors-section').style.display = 'block';
    fl.innerHTML = data.top_factors.map(f => {
      const pctBar = Math.min(f.importance * 500, 100);
      return `<div class="factor-item" style="display:flex;align-items:center;gap:.75rem;padding:.5rem 0;border-bottom:1px solid rgba(255,255,255,.05)">
        <span class="factor-name" style="font-size:.82rem;color:var(--text2);min-width:150px;flex-shrink:0">${f.feature}</span>
        <div class="factor-bar-track" style="flex:1;height:6px;background:var(--border);border-radius:100px;overflow:hidden">
          <div class="factor-bar-fill" style="width:${pctBar}%;height:100%;background:linear-gradient(90deg,var(--primary),var(--accent));border-radius:100px;transition:width 1s"></div>
        </div>
        <span style="font-size:.75rem;color:var(--text3);min-width:40px;text-align:right">${(f.importance * 100).toFixed(1)}%</span>
      </div>`;
    }).join('');
  } else {
    document.getElementById('factors-section').style.display = 'none';
  }

  // Recommendation
  const recs = {
    Low: 'This shopper appears stable. Keep engagement warm with loyalty perks and regular personalized recommendations.',
    Medium: 'Customer may be drifting. Trigger a targeted coupon, reactivation email, or product reminder campaign.',
    High: 'Urgent retention needed: offer a strong incentive, outreach from support, and a fast win-back flow.'
  };
  document.getElementById('rec-text').textContent = recs[data.risk_level] || '';
}

// Form submit
document.getElementById('predict-form').addEventListener('submit', async (e) => {
  e.preventDefault();
  const btn = document.getElementById('btn-predict');
  const btnText = document.getElementById('btn-text');
  const spinner = document.getElementById('btn-spinner');

  btn.disabled = true;
  btnText.textContent = 'Predicting...';
  spinner.classList.remove('hidden');

  try {
    const payload = getFormData();
    const res = await fetch('/api/predict', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload)
    });
    const data = await res.json();
    if (data.error) { alert('Error: ' + data.error); return; }
    showResult(data);
  } catch (err) {
    alert('Failed to connect to server. Make sure Flask is running.');
  } finally {
    btn.disabled = false;
    btnText.textContent = 'Predict Churn';
    spinner.classList.add('hidden');
  }
});

document.getElementById('btn-fill-demo').addEventListener('click', () => {
  fillForm(Math.random() > 0.5 ? DEMO_DATA : DEMO_RETAINED);
});
document.getElementById('btn-reset').addEventListener('click', () => {
  document.getElementById('predict-form').reset();
  resetResult();
});
