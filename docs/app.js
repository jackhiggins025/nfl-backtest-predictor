/* NFL Backtest Dashboard & Live Matchup Predictor */

let BACKTEST = null;
let RATINGS = null;
let TEAM_MAP = {};
let seasonChart = null;
let currentSeasonMetric = "acc";
let currentConfFilter = "ALL";

function fmtPct(v, digits = 2) {
  return (v * 100).toFixed(digits) + "%";
}

function probToMoneyline(p) {
  const clamped = Math.min(0.99, Math.max(0.01, p));
  if (clamped >= 0.5) {
    return Math.round((-100 * clamped) / (1 - clamped));
  }
  return "+" + Math.round((100 * (1 - clamped)) / clamped);
}

function formatVegasSpread(homeAbbr, awayAbbr, homeProjectedMargin) {
  if (Math.abs(homeProjectedMargin) < 0.05) return "PK (0.0)";
  if (homeProjectedMargin > 0) {
    return homeAbbr + " -" + homeProjectedMargin.toFixed(1);
  }
  return awayAbbr + " -" + Math.abs(homeProjectedMargin).toFixed(1);
}

function renderKPIs() {
  const m = BACKTEST.models;
  const meta = BACKTEST.meta;
  document.getElementById("meta-pill").textContent =
    meta.eval_seasons + " • " + meta.total_eval_games.toLocaleString() + " OOS Games • Updated " + meta.latest_data_date;

  const kpis = [
    {
      label: "Pure Ensemble SU Accuracy",
      value: fmtPct(m.ensemble.su_accuracy),
      sub: m.ensemble.su_correct.toLocaleString() + "-" + (m.ensemble.su_total - m.ensemble.su_correct).toLocaleString() + " (Zero Vegas Input)",
      color: "var(--accent)",
    },
    {
      label: "Pure Ensemble Brier Score",
      value: m.ensemble.brier_score.toFixed(5),
      sub: "Log-Loss: " + m.ensemble.log_loss.toFixed(5) + " • MAE: " + m.ensemble.mae_margin.toFixed(2) + " pts",
      color: "var(--accent-2)",
    },
    {
      label: "Market-Informed SU Accuracy",
      value: fmtPct(m.market_informed.su_accuracy),
      sub: "Brier: " + m.market_informed.brier_score.toFixed(5) + " • Log-Loss: " + m.market_informed.log_loss.toFixed(5),
      color: "var(--warn)",
    },
    {
      label: "Vegas Closing Benchmark",
      value: fmtPct(m.vegas.su_accuracy),
      sub: "Brier: " + m.vegas.brier_score.toFixed(5) + " • MAE: " + m.vegas.mae_margin.toFixed(2) + " pts",
      color: "var(--text)",
    },
  ];

  const grid = document.getElementById("kpi-grid");
  grid.innerHTML = kpis
    .map(
      (k) =>
        '<div class="kpi-card">' +
        '<div class="kpi-label">' + k.label + "</div>" +
        '<div class="kpi-value" style="color:' + k.color + '">' + k.value + "</div>" +
        '<div class="kpi-sub">' + k.sub + "</div>" +
        "</div>"
    )
    .join("");
}

function renderModelTable() {
  const order = ["elo", "rolling", "ensemble", "market_informed", "vegas"];
  const tbody = document.querySelector("#model-table tbody");
  tbody.innerHTML = order
    .map((key) => {
      const r = BACKTEST.models[key];
      const hl = key === "ensemble" ? ' class="highlight-row"' : "";
      const losses = r.su_total - r.su_correct;
      const mae = r.mae_margin != null ? r.mae_margin.toFixed(3) + " pts" : "—";
      return (
        "<tr" + hl + ">" +
        "<td><strong>" + r.label + "</strong></td>" +
        "<td>" + r.games.toLocaleString() + "</td>" +
        "<td>" + r.su_correct + "-" + losses + "-" + r.ties + "</td>" +
        "<td><strong>" + fmtPct(r.su_accuracy) + "</strong></td>" +
        "<td>" + r.brier_score.toFixed(5) + "</td>" +
        "<td>" + r.log_loss.toFixed(5) + "</td>" +
        "<td>" + mae + "</td>" +
        "</tr>"
      );
    })
    .join("");
}

function renderSeasonChart(metric = "acc") {
  const seasons = BACKTEST.seasons;
  const labels = seasons.map((s) => s.season);
  const isAcc = metric === "acc";

  const datasets = [
    {
      label: "Regularized Ensemble (Pure)",
      data: seasons.map((s) => (isAcc ? +(s.ens_acc * 100).toFixed(2) : s.ens_brier)),
      borderColor: "#10b981",
      backgroundColor: "rgba(16,185,129,0.14)",
      borderWidth: 2.5,
      tension: 0.25,
      pointRadius: 3.5,
    },
    {
      label: "Dynamic Elo",
      data: seasons.map((s) => (isAcc ? +(s.elo_acc * 100).toFixed(2) : s.elo_brier)),
      borderColor: "#38bdf8",
      borderWidth: 2,
      borderDash: [5, 4],
      tension: 0.25,
      pointRadius: 3,
    },
    {
      label: "Vegas Closing Line",
      data: seasons.map((s) => (isAcc ? +(s.vegas_acc * 100).toFixed(2) : s.vegas_brier)),
      borderColor: "#f59e0b",
      borderWidth: 2,
      tension: 0.25,
      pointRadius: 3,
    },
  ];

  if (seasonChart) seasonChart.destroy();
  const ctx = document.getElementById("season-chart").getContext("2d");
  seasonChart = new Chart(ctx, {
    type: "line",
    data: { labels, datasets },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: {
        legend: { labels: { color: "#cbd5e1", font: { size: 12 } } },
      },
      scales: {
        x: { ticks: { color: "#94a3b8" }, grid: { color: "rgba(148,163,184,0.1)" } },
        y: {
          ticks: {
            color: "#94a3b8",
            callback: (v) => (isAcc ? v + "%" : Number(v).toFixed(3)),
          },
          grid: { color: "rgba(148,163,184,0.1)" },
        },
      },
    },
  });
}

function renderCalibrationChart() {
  const ensPts = BACKTEST.calibration.ensemble
    .filter((b) => b.count > 0)
    .map((b) => ({ x: b.mean_pred * 100, y: b.actual_rate * 100 }));
  const vegasPts = BACKTEST.calibration.vegas
    .filter((b) => b.count > 0)
    .map((b) => ({ x: b.mean_pred * 100, y: b.actual_rate * 100 }));

  const ctx = document.getElementById("calibration-chart").getContext("2d");
  new Chart(ctx, {
    type: "scatter",
    data: {
      datasets: [
        {
          label: "Perfect Calibration",
          data: [{ x: 0, y: 0 }, { x: 100, y: 100 }],
          showLine: true,
          borderColor: "rgba(148,163,184,0.5)",
          borderDash: [6, 5],
          pointRadius: 0,
          borderWidth: 1.5,
        },
        {
          label: "Pure Regularized Ensemble",
          data: ensPts,
          showLine: true,
          borderColor: "#10b981",
          backgroundColor: "#10b981",
          pointRadius: 4.5,
          borderWidth: 2.2,
        },
        {
          label: "Vegas Closing Line",
          data: vegasPts,
          showLine: true,
          borderColor: "#f59e0b",
          backgroundColor: "#f59e0b",
          pointRadius: 4,
          borderWidth: 1.8,
        },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: { legend: { labels: { color: "#cbd5e1", font: { size: 12 } } } },
      scales: {
        x: {
          min: 0, max: 100,
          title: { display: true, text: "Predicted Win Prob (%)", color: "#94a3b8" },
          ticks: { color: "#94a3b8" },
          grid: { color: "rgba(148,163,184,0.1)" },
        },
        y: {
          min: 0, max: 100,
          title: { display: true, text: "Actual Win Rate (%)", color: "#94a3b8" },
          ticks: { color: "#94a3b8" },
          grid: { color: "rgba(148,163,184,0.1)" },
        },
      },
    },
  });
}

function renderBankrollChart() {
  const c15 = BACKTEST.bankroll_curve_edge_1_5pt;
  const c30 = BACKTEST.bankroll_curve_edge_3pt;
  const labels = c30.map((r) => r.season);

  const ctx = document.getElementById("bankroll-chart").getContext("2d");
  new Chart(ctx, {
    type: "line",
    data: {
      labels,
      datasets: [
        {
          label: "Edge >= 3.0 pts (Cum. Units)",
          data: c30.map((r) => r.cumulative_profit_units),
          borderColor: "#38bdf8",
          backgroundColor: "rgba(56,189,248,0.12)",
          fill: true,
          borderWidth: 2.2,
          tension: 0.25,
        },
        {
          label: "Edge >= 1.5 pts (Cum. Units)",
          data: c15.map((r) => r.cumulative_profit_units),
          borderColor: "#a78bfa",
          borderWidth: 2,
          borderDash: [5, 4],
          tension: 0.25,
        },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: { legend: { labels: { color: "#cbd5e1", font: { size: 12 } } } },
      scales: {
        x: { ticks: { color: "#94a3b8" }, grid: { color: "rgba(148,163,184,0.1)" } },
        y: {
          ticks: { color: "#94a3b8", callback: (v) => (v > 0 ? "+" : "") + v + "u" },
          grid: { color: "rgba(148,163,184,0.1)" },
        },
      },
    },
  });
}

function renderATSTable() {
  const tbody = document.querySelector("#ats-table tbody");
  tbody.innerHTML = BACKTEST.ats_buckets_ensemble
    .map((b) => {
      const wrCls = b.win_rate >= 0.5238 ? "pos" : b.win_rate >= 0.505 ? "neu" : "neg";
      const profCls = b.flat_profit_units >= 0 ? "pos" : "neg";
      const sign = b.flat_profit_units >= 0 ? "+" : "";
      const roiSign = b.flat_roi >= 0 ? "+" : "";
      return (
        "<tr>" +
        "<td><strong>" + b.bucket + "</strong></td>" +
        "<td>" + b.bets.toLocaleString() + "</td>" +
        "<td>" + b.wins + "-" + b.losses + "-" + b.pushes + "</td>" +
        '<td class="' + wrCls + '">' + fmtPct(b.win_rate) + "</td>" +
        '<td class="' + profCls + '">' + sign + b.flat_profit_units.toFixed(2) + "u</td>" +
        '<td class="' + profCls + '">' + roiSign + fmtPct(b.flat_roi) + "</td>" +
        "<td>" + b.kelly_final_bankroll.toFixed(2) + "u</td>" +
        "</tr>"
      );
    })
    .join("");
}

function renderRankingsTable() {
  const tbody = document.querySelector("#rankings-table tbody");
  const rows = RATINGS.teams.filter(
    (t) => currentConfFilter === "ALL" || t.conf === currentConfFilter
  );
  tbody.innerHTML = rows
    .map((t) => {
      const rec = t.wins + "-" + t.losses + (t.ties ? "-" + t.ties : "");
      const pdCls = t.pd_ewm6 >= 0 ? "pos" : "neg";
      const sosCls = t.sos_pd_ewm8 >= 0 ? "pos" : "neg";
      return (
        "<tr>" +
        '<td><span style="color:var(--muted);margin-right:8px;">#' + t.elo_rank + '</span><span class="dot" style="background:' + t.color + '"></span><strong>' + t.abbr + '</strong> <span style="color:var(--muted);font-size:12px;">' + t.name + "</span></td>" +
        "<td>" + t.div + "</td>" +
        "<td>" + rec + "</td>" +
        "<td><strong>" + t.elo.toFixed(1) + "</strong></td>" +
        '<td class="' + pdCls + '">' + (t.pd_ewm6 >= 0 ? "+" : "") + t.pd_ewm6.toFixed(2) + "</td>" +
        '<td class="' + sosCls + '">' + (t.sos_pd_ewm8 >= 0 ? "+" : "") + t.sos_pd_ewm8.toFixed(2) + "</td>" +
        "<td>" + t.pf_ewm8.toFixed(1) + "</td>" +
        "<td>" + t.pa_ewm8.toFixed(1) + "</td>" +
        "</tr>"
      );
    })
    .join("");
}

function computeLiveMatchup() {
  const awayAbbr = document.getElementById("away-select").value;
  const homeAbbr = document.getElementById("home-select").value;
  const away = TEAM_MAP[awayAbbr];
  const home = TEAM_MAP[homeAbbr];
  if (!away || !home) return;

  const awayRest = Number(document.getElementById("away-rest").value || 7);
  const homeRest = Number(document.getElementById("home-rest").value || 7);
  const isNeutral = document.getElementById("chk-neutral").checked ? 1 : 0;
  const isPlayoff = document.getElementById("chk-playoff").checked ? 1 : 0;
  const isDome = document.getElementById("chk-dome").checked ? 1 : 0;
  const coldWeather = document.getElementById("chk-cold").checked ? 1 : 0;
  const highWind = document.getElementById("chk-wind").checked ? 1 : 0;
  const isDiv = home.div === away.div ? 1 : 0;

  // 1. Dynamic Elo calculation
  const cfg = RATINGS.elo_config;
  const hfa = isNeutral ? 0 : cfg.hfa_elo;
  const restDiff = Math.max(-cfg.rest_diff_cap, Math.min(cfg.rest_diff_cap, homeRest - awayRest));
  const rawDiff = (home.elo - away.elo) + hfa + restDiff * cfg.rest_elo_per_day;
  const eloDiff = isPlayoff ? rawDiff * cfg.playoff_mult : rawDiff;
  const eloProb = 1 / (1 + Math.pow(10, -eloDiff / 400));
  const eloSpread = eloDiff / cfg.elo_per_point;

  // 2. Linear Regularized Ensemble calculation (exact exported weights)
  const featMap = {
    elo_diff: eloDiff,
    elo_prob: eloProb,
    pd_ewm6_diff: home.pd_ewm6 - away.pd_ewm6,
    pd_ewm14_diff: home.pd_ewm14 - away.pd_ewm14,
    pf_ewm8_diff: home.pf_ewm8 - away.pf_ewm8,
    pa_ewm8_diff: away.pa_ewm8 - home.pa_ewm8,
    sos_pd_ewm8_diff: home.sos_pd_ewm8 - away.sos_pd_ewm8,
    win_rate_ewm8_diff: home.win_rate_ewm8 - away.win_rate_ewm8,
    form_diff: home.form - away.form,
    season_pd_diff: home.season_pd - away.season_pd,
    rest_diff: restDiff,
    is_home_field: 1 - isNeutral,
    div_game: isDiv,
    is_playoff: isPlayoff,
    is_dome: isDome,
    cold_weather: coldWeather,
    high_wind: highWind,
    home_bye: homeRest >= 12 ? 1 : 0,
    away_bye: awayRest >= 12 ? 1 : 0,
  };

  const lin = RATINGS.linear_ensemble;
  let logit = lin.prob_model.intercept;
  let ridgeMargin = lin.margin_model.intercept;
  lin.feature_cols.forEach((col, i) => {
    const x = featMap[col] ?? 0;
    const zProb = (x - lin.prob_model.mean[i]) / lin.prob_model.scale[i];
    logit += zProb * lin.prob_model.coef[i];
    const zMar = (x - lin.margin_model.mean[i]) / lin.margin_model.scale[i];
    ridgeMargin += zMar * lin.margin_model.coef[i];
  });
  const lrProb = 1 / (1 + Math.exp(-logit));

  // Blend linear ensemble (65%) + pure Elo (35%)
  const ensProb = Math.min(0.99, Math.max(0.01, 0.65 * lrProb + 0.35 * eloProb));
  const ensMargin = 0.65 * ridgeMargin + 0.35 * eloSpread;
  const awayProb = 1 - ensProb;

  // Update DOM
  document.getElementById("away-abbr").textContent = away.abbr;
  document.getElementById("away-meta").textContent =
    away.name + " (#" + away.elo_rank + " • Elo " + away.elo.toFixed(0) + ")";
  document.getElementById("away-prob").textContent = fmtPct(awayProb, 1);

  document.getElementById("home-abbr").textContent = home.abbr;
  document.getElementById("home-meta").textContent =
    home.name + " (#" + home.elo_rank + " • Elo " + home.elo.toFixed(0) + ")";
  document.getElementById("home-prob").textContent = fmtPct(ensProb, 1);

  const fillAway = document.getElementById("prob-fill-away");
  const fillHome = document.getElementById("prob-fill-home");
  fillAway.style.width = (awayProb * 100).toFixed(1) + "%";
  fillAway.style.background = away.color;
  fillHome.style.width = (ensProb * 100).toFixed(1) + "%";
  fillHome.style.background = home.color;

  document.getElementById("proj-line-big").textContent = formatVegasSpread(
    home.abbr,
    away.abbr,
    ensMargin
  );
  document.getElementById("fair-ml").textContent =
    "Fair ML: " + away.abbr + " " + probToMoneyline(awayProb) + " / " + home.abbr + " " + probToMoneyline(ensProb);

  // Optional Vegas Edge Calculation
  const vegasRaw = document.getElementById("vegas-input").value;
  let edgeHtml = "Enter Vegas home line";
  if (vegasRaw !== "") {
    // Standard sportsbook input: -3.5 means home favored by 3.5 -> internal vegasSpread = +3.5
    const vegasHomeMargin = -Number(vegasRaw);
    const edge = ensMargin - vegasHomeMargin;
    const pick = edge >= 0 ? home.abbr : away.abbr;
    const cls = Math.abs(edge) >= 3.0 ? "pos" : "neu";
    edgeHtml = '<span class="' + cls + '">' + pick + " (" + (edge >= 0 ? "+" : "") + edge.toFixed(1) + " pts)</span>";
  }

  document.getElementById("prediction-summary").innerHTML = [
    { label: "Dynamic Elo Model", val: home.abbr + " " + fmtPct(eloProb, 1) + " (" + formatVegasSpread(home.abbr, away.abbr, eloSpread) + ")" },
    { label: "Regularized Linear", val: home.abbr + " " + fmtPct(lrProb, 1) + " (" + formatVegasSpread(home.abbr, away.abbr, ridgeMargin) + ")" },
    { label: "SOS Net Diff (8g)", val: (featMap.sos_pd_ewm8_diff >= 0 ? "+" : "") + featMap.sos_pd_ewm8_diff.toFixed(2) + " pts" },
    { label: "Rest & Site Adj", val: (hfa / 25).toFixed(1) + " HFA / " + ((restDiff * cfg.rest_elo_per_day) / 25).toFixed(2) + " Rest" },
    { label: "ATS Edge vs Input", val: edgeHtml },
  ]
    .map(
      (s) =>
        '<div class="mini-stat"><div class="label">' + s.label + '</div><div class="val">' + s.val + "</div></div>"
    )
    .join("");
}

function initPredictorSelectors() {
  const awaySel = document.getElementById("away-select");
  const homeSel = document.getElementById("home-select");
  const sortedByName = [...RATINGS.teams].sort((a, b) => a.abbr.localeCompare(b.abbr));
  const opts = sortedByName
    .map((t) => '<option value="' + t.abbr + '">' + t.abbr + " — " + t.name + " (Elo " + t.elo.toFixed(0) + ")</option>")
    .join("");
  awaySel.innerHTML = opts;
  homeSel.innerHTML = opts;

  // Default to #2 at #1
  homeSel.value = RATINGS.teams[0].abbr;
  awaySel.value = RATINGS.teams[1].abbr;

  document.getElementById("ratings-as-of").textContent =
    "Team ratings updated through " +
    RATINGS.meta.as_of_date +
    " (" +
    RATINGS.meta.latest_season +
    " season, " +
    RATINGS.meta.games_in_latest_season +
    " games played).";

  [
    "away-select",
    "home-select",
    "away-rest",
    "home-rest",
    "vegas-input",
    "chk-neutral",
    "chk-playoff",
    "chk-dome",
    "chk-cold",
    "chk-wind",
  ].forEach((id) => {
    document.getElementById(id).addEventListener("input", computeLiveMatchup);
    document.getElementById(id).addEventListener("change", computeLiveMatchup);
  });

  computeLiveMatchup();
}

async function boot() {
  const [btRes, trRes] = await Promise.all([
    fetch("data/backtest_results.json"),
    fetch("data/team_ratings.json"),
  ]);
  BACKTEST = await btRes.json();
  RATINGS = await trRes.json();
  RATINGS.teams.forEach((t) => {
    TEAM_MAP[t.abbr] = t;
  });

  renderKPIs();
  renderModelTable();
  renderSeasonChart("acc");
  renderCalibrationChart();
  renderBankrollChart();
  renderATSTable();
  renderRankingsTable();
  initPredictorSelectors();

  document.querySelectorAll("[data-metric]").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("[data-metric]").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      currentSeasonMetric = btn.dataset.metric;
      renderSeasonChart(currentSeasonMetric);
    });
  });

  document.querySelectorAll("[data-conf]").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("[data-conf]").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      currentConfFilter = btn.dataset.conf;
      renderRankingsTable();
    });
  });
}

boot().catch((err) => {
  console.error("Failed to load backtest JSON:", err);
  document.getElementById("meta-pill").textContent = "Error loading backtest JSON";
});
