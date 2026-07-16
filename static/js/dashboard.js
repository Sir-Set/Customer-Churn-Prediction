// dashboard.js - Analytics Dashboard

let charts = {};

function destroyCharts() {
  Object.values(charts).forEach(c => c && c.destroy());
  charts = {};
}

const CHART_DEFAULTS = {
  plugins: { legend: { labels: { color: '#94a3b8', font: { family: 'Inter' } } } },
  scales: {
    x: { ticks: { color: '#64748b' }, grid: { color: '#1e1e30' } },
    y: { ticks: { color: '#64748b' }, grid: { color: '#1e1e30' } }
  }
};

async function loadDashboard() {
  destroyCharts();
  try {
    const [statsRes, metricsRes] = await Promise.all([
      fetch('/api/dataset-stats'),
      fetch('/api/metrics')
    ]);
    const stats = await statsRes.json();
    const metrics = await metricsRes.json();

    if (stats.error || metrics.error) {
      document.querySelector('.dashboard-page').innerHTML +=
        '<div class="error-msg" style="margin-top:2rem">⚠️ Train the model first: <code>py -3 model/train_model.py</code></div>';
      return;
    }

    fillKPIs(stats, metrics);
    drawChurnPie(stats);
    drawModelBar(metrics);
    drawContractChart(stats);
    drawInternetChart(stats);
    drawPaymentChart(stats);
    drawGenderChart(stats);
    drawMetricsTable(metrics);
    drawInsights(stats);
  } catch (e) {
    console.error(e);
    document.querySelector('.dashboard-page').innerHTML +=
      '<div class="error-msg" style="margin-top:2rem">⚠️ Could not connect to server. Make sure Flask is running on port 5000.</div>';
  }
}

function fillKPIs(s, metrics) {
  document.getElementById('kpi-total').textContent = s.total_customers.toLocaleString();
  document.getElementById('kpi-churned').textContent = s.churned.toLocaleString();
  document.getElementById('kpi-retained').textContent = s.retained.toLocaleString();
  document.getElementById('kpi-churn-rate').textContent = s.churn_rate + '%';
  document.getElementById('kpi-retain-rate').textContent = (100 - s.churn_rate).toFixed(2) + '%';
  const avgTenure = s.avg_tenure ?? s.avg_Tenure ?? s.avg_tenure_months ?? '—';
  const avgMonthly = s.avg_monthly_charges ?? s.avg_MonthlyCharges ?? s.avg_purchase_value ?? '—';
  document.getElementById('kpi-tenure').textContent = avgTenure;
  document.getElementById('kpi-monthly').textContent = avgMonthly === '—' ? '—' : '$' + avgMonthly;
  const best = metrics.reduce((a, b) => a.f1 > b.f1 ? a : b);
  document.getElementById('kpi-f1').textContent = (best.f1 * 100).toFixed(2) + '%';
  document.getElementById('kpi-model-name').textContent = best.name;
}

function drawChurnPie(s) {
  const ctx = document.getElementById('churnPieChart').getContext('2d');
  charts.pie = new Chart(ctx, {
    type: 'doughnut',
    data: {
      labels: ['Retained', 'Churned'],
      datasets: [{ data: [s.retained, s.churned],
        backgroundColor: ['#22c55e', '#ef4444'],
        borderColor: '#12121f', borderWidth: 3 }]
    },
    options: { plugins: { legend: { labels: { color: '#94a3b8' } } }, cutout: '65%' }
  });
}

function drawModelBar(metrics) {
  const ctx = document.getElementById('modelBarChart').getContext('2d');
  const keys = ['accuracy', 'precision', 'recall', 'f1', 'roc_auc'];
  const colors = ['#6366f1', '#22d3ee', '#f59e0b', '#ef4444'];
  charts.bar = new Chart(ctx, {
    type: 'bar',
    data: {
      labels: keys.map(k => k.toUpperCase()),
      datasets: metrics.map((m, i) => ({
        label: m.name,
        data: keys.map(k => parseFloat((m[k] * 100).toFixed(2))),
        backgroundColor: colors[i] + 'cc', borderColor: colors[i], borderWidth: 1, borderRadius: 4
      }))
    },
    options: { ...CHART_DEFAULTS, scales: { ...CHART_DEFAULTS.scales, y: { ...CHART_DEFAULTS.scales.y, max: 110, ticks: { color: '#64748b', callback: v => v + '%' } } } }
  });
}

function drawContractChart(s) {
  if (!s.churn_by_contract) return;
  const ctx = document.getElementById('contractChart').getContext('2d');
  const labels = Object.keys(s.churn_by_contract);
  const vals = Object.values(s.churn_by_contract).map(v => (v * 100).toFixed(2));
  charts.contract = new Chart(ctx, {
    type: 'bar',
    data: {
      labels,
      datasets: [{ label: 'Churn Rate %', data: vals,
        backgroundColor: ['#ef4444cc', '#f59e0bcc', '#22c55ecc'],
        borderColor: ['#ef4444', '#f59e0b', '#22c55e'], borderWidth: 1, borderRadius: 6 }]
    },
    options: { ...CHART_DEFAULTS, plugins: { legend: { display: false } },
      scales: { ...CHART_DEFAULTS.scales, y: { ...CHART_DEFAULTS.scales.y, ticks: { color: '#64748b', callback: v => v + '%' } } } }
  });
}

function drawInternetChart(s) {
  if (!s.churn_by_internet) return;
  const ctx = document.getElementById('internetChart').getContext('2d');
  const labels = Object.keys(s.churn_by_internet);
  const vals = Object.values(s.churn_by_internet).map(v => (v * 100).toFixed(2));
  charts.internet = new Chart(ctx, {
    type: 'bar',
    data: {
      labels,
      datasets: [{ label: 'Churn Rate %', data: vals,
        backgroundColor: ['#6366f1cc', '#22d3eecc', '#a855f7cc'],
        borderColor: ['#6366f1', '#22d3ee', '#a855f7'], borderWidth: 1, borderRadius: 6 }]
    },
    options: { ...CHART_DEFAULTS, plugins: { legend: { display: false } },
      scales: { ...CHART_DEFAULTS.scales, y: { ...CHART_DEFAULTS.scales.y, ticks: { color: '#64748b', callback: v => v + '%' } } } }
  });
}

function drawPaymentChart(s) {
  if (!s.payment_distribution) return;
  const ctx = document.getElementById('paymentChart').getContext('2d');
  charts.payment = new Chart(ctx, {
    type: 'bar',
    data: {
      labels: Object.keys(s.payment_distribution),
      datasets: [{ label: 'Customers', data: Object.values(s.payment_distribution),
        backgroundColor: '#6366f1cc', borderColor: '#6366f1', borderWidth: 1, borderRadius: 4 }]
    },
    options: { ...CHART_DEFAULTS, indexAxis: 'y', plugins: { legend: { display: false } } }
  });
}

function drawGenderChart(s) {
  if (!s.gender_distribution) return;
  const ctx = document.getElementById('genderChart').getContext('2d');
  charts.gender = new Chart(ctx, {
    type: 'pie',
    data: {
      labels: Object.keys(s.gender_distribution),
      datasets: [{ data: Object.values(s.gender_distribution),
        backgroundColor: ['#6366f1', '#22d3ee'], borderColor: '#12121f', borderWidth: 3 }]
    },
    options: { plugins: { legend: { labels: { color: '#94a3b8' } } } }
  });
}

function drawMetricsTable(metrics) {
  const wrap = document.getElementById('dash-metrics-table');
  const best = metrics.reduce((a, b) => a.f1 > b.f1 ? a : b);
  const keys = ['accuracy', 'precision', 'recall', 'f1', 'roc_auc'];
  let html = `<table class="metrics-table"><thead><tr>
    <th>Model</th><th>Accuracy</th><th>Precision</th><th>Recall</th><th>F1 Score</th><th>ROC-AUC</th>
  </tr></thead><tbody>`;
  metrics.forEach(m => {
    const isBest = m.name === best.name;
    html += `<tr class="${isBest ? 'best-row' : ''}">
      <td><strong>${m.name}</strong>${isBest ? ' <span class="best-badge">★ Best</span>' : ''}</td>
      ${keys.map(k => `<td>${(m[k] * 100).toFixed(2)}%</td>`).join('')}
    </tr>`;
  });
  html += '</tbody></table>';
  wrap.innerHTML = html;
}

function drawInsights(s) {
  const grid = document.getElementById('insight-grid');
  if (!s.churn_by_contract || !s.churn_by_internet) {
    grid.innerHTML = '<p class="section-desc">Insights will appear when segmentation fields are available in your dataset.</p>';
    return;
  }
  const items = [
    { label: 'Month-to-Month Churn', val: s.churn_by_contract['Month-to-month'], desc: 'Highest risk contract type' },
    { label: 'Fiber Optic Churn', val: s.churn_by_internet['Fiber optic'], desc: 'High churn despite premium service' },
    { label: 'No Internet Churn', val: s.churn_by_internet['No'], desc: 'Low risk — stable customers' },
    { label: 'Two Year Contract Churn', val: s.churn_by_contract['Two year'], desc: 'Most loyal customers' },
  ];
  grid.innerHTML = items.map(item => {
    const pct = item.val ? (item.val * 100).toFixed(1) : '0.0';
    const color = item.val > 0.3 ? '#ef4444' : item.val > 0.15 ? '#f59e0b' : '#22c55e';
    return `<div class="insight-card">
      <div class="insight-label">${item.label}</div>
      <div class="insight-val" style="color:${color}">${pct}%</div>
      <div class="insight-sub">${item.desc}</div>
      <div class="insight-bar-track">
        <div class="insight-bar-fill" style="width:${pct}%;background:${color}"></div>
      </div>
    </div>`;
  }).join('');
}

// Auto-load
loadDashboard();
