/* ==========================================================================
   House Price Prediction Using Linear Regression — Real Browser OLS Engine
   ========================================================================== */

(function () {
  'use strict';

  /* ------------------------------------------------------------------------
     1. Illustrative Sample Dataset (40 Homes)
        Clearly labeled as sample data in the UI; users can upload their CSV!
     ------------------------------------------------------------------------ */
  const SAMPLE_DATASET = [
    { sqft: 850,  beds: 1, baths: 1,   price: 178000 },
    { sqft: 980,  beds: 2, baths: 1,   price: 205000 },
    { sqft: 1120, beds: 2, baths: 1.5, price: 234000 },
    { sqft: 1200, beds: 2, baths: 1.5, price: 242000 },
    { sqft: 1280, beds: 2, baths: 2,   price: 268000 },
    { sqft: 1350, beds: 3, baths: 1.5, price: 274000 },
    { sqft: 1420, beds: 3, baths: 2,   price: 298000 },
    { sqft: 1490, beds: 2, baths: 2,   price: 289000 },
    { sqft: 1550, beds: 3, baths: 2,   price: 315000 },
    { sqft: 1620, beds: 3, baths: 2,   price: 326000 },
    { sqft: 1690, beds: 3, baths: 2,   price: 332000 },
    { sqft: 1750, beds: 3, baths: 2.5, price: 356000 },
    { sqft: 1820, beds: 3, baths: 2,   price: 348000 },
    { sqft: 1890, beds: 3, baths: 2.5, price: 374000 },
    { sqft: 1960, beds: 4, baths: 2,   price: 381000 },
    { sqft: 2040, beds: 3, baths: 2.5, price: 392000 },
    { sqft: 2100, beds: 3, baths: 2,   price: 388000 },
    { sqft: 2180, beds: 4, baths: 2.5, price: 425000 },
    { sqft: 2260, beds: 4, baths: 2.5, price: 438000 },
    { sqft: 2340, beds: 3, baths: 3,   price: 446000 },
    { sqft: 2420, beds: 4, baths: 2.5, price: 459000 },
    { sqft: 2510, beds: 4, baths: 3,   price: 486000 },
    { sqft: 2600, beds: 4, baths: 3,   price: 498000 },
    { sqft: 2680, beds: 3, baths: 2.5, price: 472000 },
    { sqft: 2790, beds: 4, baths: 3,   price: 522000 },
    { sqft: 2880, beds: 4, baths: 3.5, price: 549000 },
    { sqft: 2960, beds: 5, baths: 3,   price: 556000 },
    { sqft: 3080, beds: 4, baths: 3,   price: 564000 },
    { sqft: 3180, beds: 4, baths: 3.5, price: 598000 },
    { sqft: 3290, beds: 5, baths: 3.5, price: 618000 },
    { sqft: 3420, beds: 4, baths: 3.5, price: 629000 },
    { sqft: 3560, beds: 5, baths: 4,   price: 668000 },
    { sqft: 3690, beds: 5, baths: 3.5, price: 676000 },
    { sqft: 3820, beds: 5, baths: 4,   price: 712000 },
    { sqft: 3980, beds: 4, baths: 3.5, price: 702000 },
    { sqft: 4120, beds: 5, baths: 4,   price: 758000 },
    { sqft: 4280, beds: 5, baths: 4.5, price: 792000 },
    { sqft: 4450, beds: 6, baths: 4,   price: 805000 },
    { sqft: 4620, beds: 5, baths: 4.5, price: 842000 },
    { sqft: 4850, beds: 6, baths: 5,   price: 896000 }
  ];

  /* ------------------------------------------------------------------------
     2. 10-Step Workflow Definitions
     ------------------------------------------------------------------------ */
  const WORKFLOW = [
    { num: '01', title: 'Dataset', desc: 'Start with a tabular residential housing dataset containing square footage, bedroom count, bathroom count, and recorded sale prices.', code: `# Example schema\n# columns: sqft, bedrooms, bathrooms, price\nprint("Dataset ready for loading")` },
    { num: '02', title: 'Data Loading', desc: 'Load the CSV file into a Pandas DataFrame inside Google Colab and inspect rows, data types, and summary statistics.', code: `import pandas as pd\ndf = pd.read_csv("house_prices.csv")\nprint(df.head())\nprint(df.info())` },
    { num: '03', title: 'Data Preprocessing', desc: 'Check for missing values, remove duplicates or invalid rows, and ensure all numeric columns are cleanly formatted.', code: `df = df.dropna()\ndf = df.drop_duplicates()\nprint(df.isnull().sum())` },
    { num: '04', title: 'Feature Selection', desc: 'Choose the most relevant predictive inputs (X: square footage, bedrooms, bathrooms) and isolate the target variable (y: house price).', code: `features = ["sqft", "bedrooms", "bathrooms"]\nX = df[features]\ny = df["price"]` },
    { num: '05', title: 'Train-Test Split', desc: 'Split the dataset so the model learns from training examples and is fairly evaluated on unseen test properties.', code: `from sklearn.model_selection import train_test_split\nX_train, X_test, y_train, y_test = train_test_split(\n    X, y, test_size=0.2, random_state=42\n)` },
    { num: '06', title: 'Linear Regression Model', desc: 'Instantiate Scikit-learn’s Ordinary Least Squares LinearRegression estimator to model the linear price relationship.', code: `from sklearn.linear_model import LinearRegression\nmodel = LinearRegression()` },
    { num: '07', title: 'Model Training', desc: 'Fit the regression model on X_train and y_train to compute the optimal intercept (β₀) and feature coefficients (β₁, β₂, β₃).', code: `model.fit(X_train, y_train)\nprint("Intercept:", model.intercept_)\nprint("Coefficients:", model.coef_)` },
    { num: '08', title: 'Price Prediction', desc: 'Generate continuous house price predictions on the held-out test set—or pass in any custom property configuration.', code: `y_pred = model.predict(X_test)\nnew_home = [[2000, 3, 2]]\nprint("Predicted:", model.predict(new_home)[0])` },
    { num: '09', title: 'Model Evaluation', desc: 'Quantify regression accuracy using R² score, Mean Absolute Error (MAE), Mean Squared Error (MSE), and Root Mean Squared Error (RMSE).', code: `from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score\nmae = mean_absolute_error(y_test, y_pred)\nrmse = mean_squared_error(y_test, y_pred) ** 0.5\nr2 = r2_score(y_test, y_pred)` },
    { num: '10', title: 'Visualization & Results', desc: 'Plot Actual vs. Predicted scatter charts, regression trends, and residuals with Matplotlib to diagnose prediction quality.', code: `import matplotlib.pyplot as plt\nplt.scatter(y_test, y_pred, color="#0f4c4c")\nplt.xlabel("Actual Price")\nplt.ylabel("Predicted Price")\nplt.title("Actual vs. Predicted")\nplt.show()` }
  ];

  /* ------------------------------------------------------------------------
     3. Pure JavaScript OLS Solver: β = (XᵀX)⁻¹ Xᵀy via Gauss-Jordan
     ------------------------------------------------------------------------ */
  function solveLinearSystem(A, b) {
    const n = b.length;
    const M = A.map((row, i) => [...row, b[i]]);
    for (let col = 0; col < n; col++) {
      // Partial pivoting
      let pivotRow = col;
      for (let r = col + 1; r < n; r++) {
        if (Math.abs(M[r][col]) > Math.abs(M[pivotRow][col])) pivotRow = r;
      }
      [M[col], M[pivotRow]] = [M[pivotRow], M[col]];
      let diag = M[col][col];
      if (Math.abs(diag) < 1e-10) diag = 1e-6; // tiny ridge safety for collinear uploads
      for (let j = col; j <= n; j++) M[col][j] /= diag;
      for (let r = 0; r < n; r++) {
        if (r === col) continue;
        const factor = M[r][col];
        for (let j = col; j <= n; j++) M[r][j] -= factor * M[col][j];
      }
    }
    return M.map(row => row[n]);
  }

  function fitOLS(rows) {
    const p = 4; // [1, sqft, beds, baths]
    const XtX = Array.from({ length: p }, () => Array(p).fill(0));
    const Xty = Array(p).fill(0);

    for (const r of rows) {
      const x = [1, r.sqft, r.beds, r.baths];
      for (let i = 0; i < p; i++) {
        Xty[i] += x[i] * r.price;
        for (let j = 0; j < p; j++) {
          XtX[i][j] += x[i] * x[j];
        }
      }
    }
    // Minimal numerical stabilizer on slope diagonals
    for (let i = 1; i < p; i++) XtX[i][i] += 1e-8;
    const beta = solveLinearSystem(XtX, Xty);
    return {
      intercept: beta[0],
      sqft: beta[1],
      beds: beta[2],
      baths: beta[3]
    };
  }

  function predict(model, r) {
    return model.intercept + model.sqft * r.sqft + model.beds * r.beds + model.baths * r.baths;
  }

  function evaluate(model, rows) {
    if (!rows.length) return { r2: 0, mae: 0, mse: 0, rmse: 0 };
    const meanY = rows.reduce((s, r) => s + r.price, 0) / rows.length;
    let ssRes = 0, ssTot = 0, absErr = 0;
    for (const r of rows) {
      const err = r.price - predict(model, r);
      ssRes += err * err;
      ssTot += (r.price - meanY) ** 2;
      absErr += Math.abs(err);
    }
    const mse = ssRes / rows.length;
    return {
      r2: ssTot === 0 ? 1 : 1 - ssRes / ssTot,
      mae: absErr / rows.length,
      mse,
      rmse: Math.sqrt(mse)
    };
  }

  function seededShuffle(arr, seed) {
    const copy = arr.map((item, idx) => ({ ...item, origIdx: idx }));
    let s = seed;
    for (let i = copy.length - 1; i > 0; i--) {
      s = (s * 1664525 + 1013904223) % 4294967296;
      const j = Math.floor((s / 4294967296) * (i + 1));
      [copy[i], copy[j]] = [copy[j], copy[i]];
    }
    return copy;
  }

  /* ------------------------------------------------------------------------
     State & Formatters
     ------------------------------------------------------------------------ */
  let dataset = SAMPLE_DATASET.map(r => ({ ...r }));
  let datasetSource = 'Illustrative Sample Dataset';
  let splitPct = 80;
  let splitSeed = 42;
  let activeViz = 'avp';
  let splitFilter = 'all';
  let state = { sqft: 2000, beds: 3, baths: 2 };
  let fitted = null;
  let annotatedRows = [];
  let testMetrics = null;
  let trainMetrics = null;

  const fmtUSD = n => {
    const sign = n < 0 ? '-' : '';
    return `${sign}$${Math.round(Math.abs(n)).toLocaleString('en-US')}`;
  };
  const fmtNum = n => Math.round(n).toLocaleString('en-US');

  const toastEl = document.getElementById('toast');
  let toastTimer = null;
  function showToast(msg) {
    toastEl.textContent = msg;
    toastEl.classList.add('show');
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => toastEl.classList.remove('show'), 2400);
  }

  /* ------------------------------------------------------------------------
     Core Re-Train & UI Refresh
     ------------------------------------------------------------------------ */
  function retrain() {
    const shuffled = seededShuffle(dataset, splitSeed);
    const trainCount = Math.max(4, Math.min(dataset.length - 2, Math.round((dataset.length * splitPct) / 100)));
    const trainRows = shuffled.slice(0, trainCount);
    const testRows = shuffled.slice(trainCount);

    fitted = fitOLS(trainRows);
    trainMetrics = evaluate(fitted, trainRows);
    testMetrics = evaluate(fitted, testRows);

    const trainSet = new Set(trainRows.map(r => r.origIdx));
    annotatedRows = dataset.map((r, i) => {
      const pred = predict(fitted, r);
      return {
        ...r,
        id: i + 1,
        split: trainSet.has(i) ? 'train' : 'test',
        pred,
        resid: r.price - pred
      };
    });

    // Update KPIs & Metrics
    document.getElementById('datasetLabel').textContent = `${datasetSource} · ${dataset.length} Homes`;
    document.getElementById('kpiR2').textContent = testMetrics.r2.toFixed(3);
    document.getElementById('kpiSplit').textContent = `${splitPct} / ${100 - splitPct}`;
    document.getElementById('kpiRows').textContent = `${dataset.length} Rows`;
    document.getElementById('splitLabel').textContent = `${splitPct}% Train / ${100 - splitPct}% Test`;

    document.getElementById('mR2').textContent = testMetrics.r2.toFixed(4);
    document.getElementById('mMAE').textContent = fmtUSD(testMetrics.mae);
    document.getElementById('mRMSE').textContent = fmtUSD(testMetrics.rmse);
    document.getElementById('mMSE').textContent = `${(testMetrics.mse / 1e6).toFixed(1)}M`;

    document.getElementById('splitCounts').textContent = `${trainRows.length} Train / ${testRows.length} Test rows`;
    document.getElementById('trainR2Note').textContent = trainMetrics.r2.toFixed(4);

    // Coefficient List
    document.getElementById('coefList').innerHTML = `
      <div class="coef-row"><span>Intercept (β₀)</span><strong>${fmtUSD(fitted.intercept)}</strong></div>
      <div class="coef-row"><span>Square Footage (β₁ / sq ft)</span><strong>${fmtUSD(fitted.sqft)}</strong></div>
      <div class="coef-row"><span>Bedrooms (β₂ / room)</span><strong>${fmtUSD(fitted.beds)}</strong></div>
      <div class="coef-row"><span>Bathrooms (β₃ / bath)</span><strong>${fmtUSD(fitted.baths)}</strong></div>
    `;

    // Hero live readout
    const heroEst = predict(fitted, { sqft: 2000, beds: 3, baths: 2 });
    document.getElementById('heroEst').textContent = fmtUSD(heroEst);
    const eqSign = v => (v >= 0 ? `+ ${fmtUSD(v)}` : `- ${fmtUSD(Math.abs(v))}`);
    const eqText = `ŷ = ${fmtUSD(fitted.intercept)} ${eqSign(fitted.sqft)}·SqFt ${eqSign(fitted.beds)}·Beds ${eqSign(fitted.baths)}·Baths`;
    document.getElementById('heroEq').textContent = eqText;
    document.getElementById('equationBox').textContent = eqText;

    updatePrediction();
    renderMainChart();
    renderDatasetTable();
  }

  function updatePrediction() {
    if (!fitted) return;
    document.getElementById('sqftVal').textContent = `${fmtNum(state.sqft)} sq ft`;
    document.getElementById('bedsVal').textContent = String(state.beds);
    document.getElementById('bathsVal').textContent = String(state.baths);

    const baseC = fitted.intercept;
    const sqftC = fitted.sqft * state.sqft;
    const bedsC = fitted.beds * state.beds;
    const bathsC = fitted.baths * state.baths;
    const total = baseC + sqftC + bedsC + bathsC;

    document.getElementById('predPrice').textContent = fmtUSD(Math.max(0, total));
    document.getElementById('predPerSqft').textContent = `${fmtUSD(Math.max(0, total) / state.sqft)} / sq ft`;
    document.getElementById('predRange').textContent = `± RMSE Band: ${fmtUSD(Math.max(0, total - testMetrics.rmse))} – ${fmtUSD(total + testMetrics.rmse)}`;

    const denom = Math.abs(baseC) + Math.abs(sqftC) + Math.abs(bedsC) + Math.abs(bathsC) || 1;
    document.getElementById('bdBase').textContent = fmtUSD(baseC);
    document.getElementById('bdSqft').textContent = fmtUSD(sqftC);
    document.getElementById('bdBeds').textContent = fmtUSD(bedsC);
    document.getElementById('bdBaths').textContent = fmtUSD(bathsC);

    document.getElementById('barBase').style.width = `${Math.min(100, (Math.abs(baseC) / denom) * 100).toFixed(1)}%`;
    document.getElementById('barSqft').style.width = `${Math.min(100, (Math.abs(sqftC) / denom) * 100).toFixed(1)}%`;
    document.getElementById('barBeds').style.width = `${Math.min(100, (Math.abs(bedsC) / denom) * 100).toFixed(1)}%`;
    document.getElementById('barBaths').style.width = `${Math.min(100, (Math.abs(bathsC) / denom) * 100).toFixed(1)}%`;
  }

  /* ------------------------------------------------------------------------
     Interactive SVG Charts (Actual vs Pred, SqFt Regression, Residuals)
     ------------------------------------------------------------------------ */
  function renderMainChart() {
    const W = 640, H = 315;
    const pad = { l: 64, r: 22, t: 20, b: 42 };
    const pw = W - pad.l - pad.r;
    const ph = H - pad.t - pad.b;

    const prices = annotatedRows.map(r => r.price);
    const preds = annotatedRows.map(r => r.pred);
    const sqfts = annotatedRows.map(r => r.sqft);
    const resids = annotatedRows.map(r => r.resid);

    let xMin, xMax, yMin, yMax, xLabel, yLabel, title, sub;
    if (activeViz === 'avp') {
      const lo = Math.min(...prices, ...preds) * 0.92;
      const hi = Math.max(...prices, ...preds) * 1.05;
      xMin = lo; xMax = hi; yMin = lo; yMax = hi;
      xLabel = 'Actual House Price ($)'; yLabel = 'Predicted ($)';
      title = 'Actual vs. Predicted House Prices';
      sub = 'Points hugging the dashed diagonal line represent accurate predictions.';
    } else if (activeViz === 'sqft') {
      xMin = Math.min(...sqfts) * 0.9; xMax = Math.max(...sqfts) * 1.05;
      yMin = Math.min(...prices) * 0.88; yMax = Math.max(...prices) * 1.08;
      xLabel = 'Square Footage'; yLabel = 'House Price ($)';
      title = 'Square Footage vs. House Price (Trend Line)';
      sub = 'Dashed line shows fitted price holding bedrooms & bathrooms at dataset averages.';
    } else {
      xMin = Math.min(...preds) * 0.92; xMax = Math.max(...preds) * 1.05;
      const maxAbs = Math.max(...resids.map(Math.abs), 10000) * 1.2;
      yMin = -maxAbs; yMax = maxAbs;
      xLabel = 'Predicted Price ($)'; yLabel = 'Residual ($)';
      title = 'Residual Plot (Actual − Predicted)';
      sub = 'Randomly scattered residuals centered near $0 indicate a well-behaved linear fit.';
    }

    document.getElementById('vizTitle').textContent = title;
    document.getElementById('vizSub').textContent = sub;

    const xOf = v => pad.l + ((v - xMin) / (xMax - xMin || 1)) * pw;
    const yOf = v => pad.t + (1 - (v - yMin) / (yMax - yMin || 1)) * ph;

    const fmtAxis = (v, isSqft = false) => isSqft
      ? `${Math.round(v).toLocaleString()}`
      : (Math.abs(v) >= 1000 ? `$${Math.round(v / 1000)}k` : `$${Math.round(v)}`);

    let grid = '';
    for (let i = 0; i <= 4; i++) {
      const yVal = yMin + (i / 4) * (yMax - yMin);
      const y = yOf(yVal);
      grid += `<line x1="${pad.l}" y1="${y}" x2="${W - pad.r}" y2="${y}" stroke="#E3E0D7" stroke-dasharray="${i === 0 ? '' : '4 4'}"/>`;
      grid += `<text x="${pad.l - 8}" y="${y + 4}" text-anchor="end" font-family="JetBrains Mono, monospace" font-size="10.5" fill="#647177">${fmtAxis(yVal)}</text>`;

      const xVal = xMin + (i / 4) * (xMax - xMin);
      const x = xOf(xVal);
      grid += `<text x="${x}" y="${H - 22}" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="10.5" fill="#647177">${fmtAxis(xVal, activeViz === 'sqft')}</text>`;
    }

    // Reference line
    let refLine = '';
    if (activeViz === 'avp') {
      refLine = `<line x1="${xOf(xMin)}" y1="${yOf(yMin)}" x2="${xOf(xMax)}" y2="${yOf(yMax)}" stroke="#C25E28" stroke-width="2" stroke-dasharray="6 4"/>`;
    } else if (activeViz === 'sqft') {
      const avgBeds = dataset.reduce((s, r) => s + r.beds, 0) / dataset.length;
      const avgBaths = dataset.reduce((s, r) => s + r.baths, 0) / dataset.length;
      const y1 = predict(fitted, { sqft: xMin, beds: avgBeds, baths: avgBaths });
      const y2 = predict(fitted, { sqft: xMax, beds: avgBeds, baths: avgBaths });
      refLine = `<line x1="${xOf(xMin)}" y1="${yOf(y1)}" x2="${xOf(xMax)}" y2="${yOf(y2)}" stroke="#C25E28" stroke-width="2.4" stroke-dasharray="6 4"/>`;
    } else {
      refLine = `<line x1="${pad.l}" y1="${yOf(0)}" x2="${W - pad.r}" y2="${yOf(0)}" stroke="#C25E28" stroke-width="2" stroke-dasharray="6 4"/>`;
    }

    const dots = annotatedRows.map(r => {
      const cx = activeViz === 'avp' ? xOf(r.price) : activeViz === 'sqft' ? xOf(r.sqft) : xOf(r.pred);
      const cy = activeViz === 'avp' ? yOf(r.pred) : activeViz === 'sqft' ? yOf(r.price) : yOf(r.resid);
      const fill = r.split === 'test' ? '#C25E28' : '#0F4C4C';
      return `<circle class="pt" data-row-id="${r.id}" cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="${r.split === 'test' ? 6 : 4.8}" fill="${fill}" fill-opacity="0.82" stroke="#FFFFFF" stroke-width="1.5" style="cursor:pointer"/>`;
    }).join('');

    const legend = `
      <g transform="translate(${pad.l + 6}, ${pad.t + 8})">
        <circle cx="5" cy="0" r="4.5" fill="#0F4C4C"/><text x="14" y="4" font-family="Inter, sans-serif" font-size="11" fill="#39464B">Train</text>
        <circle cx="60" cy="0" r="5" fill="#C25E28"/><text x="70" y="4" font-family="Inter, sans-serif" font-size="11" fill="#39464B">Test</text>
        <line x1="112" y1="0" x2="132" y2="0" stroke="#C25E28" stroke-width="2" stroke-dasharray="4 3"/>
        <text x="138" y="4" font-family="Inter, sans-serif" font-size="11" fill="#39464B">${activeViz === 'avp' ? 'Ideal y = ŷ' : activeViz === 'sqft' ? 'OLS Trend' : 'Zero Error'}</text>
      </g>
    `;

    const chartEl = document.getElementById('mainChart');
    chartEl.innerHTML = `
      <svg viewBox="0 0 ${W} ${H}" role="img" aria-label="${title}">
        ${grid}
        ${refLine}
        ${dots}
        ${legend}
        <text x="${pad.l + pw / 2}" y="${H - 4}" text-anchor="middle" font-family="Inter, sans-serif" font-size="11.5" font-weight="600" fill="#39464B">${xLabel}</text>
        <text x="16" y="${pad.t + ph / 2}" text-anchor="middle" font-family="Inter, sans-serif" font-size="11.5" font-weight="600" fill="#39464B" transform="rotate(-90 16 ${pad.t + ph / 2})">${yLabel}</text>
      </svg>
    `;

    const tooltip = document.getElementById('chartTooltip');
    chartEl.querySelectorAll('.pt').forEach(dot => {
      dot.addEventListener('mouseenter', () => {
        const row = annotatedRows.find(x => x.id === Number(dot.dataset.rowId));
        if (!row) return;
        dot.setAttribute('r', '8');
        tooltip.textContent = `#${row.id} [${row.split.toUpperCase()}] · ${fmtNum(row.sqft)} sqft, ${row.beds}bd, ${row.baths}ba | Actual: ${fmtUSD(row.price)} | Predicted: ${fmtUSD(row.pred)} | Residual: ${row.resid >= 0 ? '+' : ''}${fmtUSD(row.resid)}`;
      });
      dot.addEventListener('mouseleave', () => {
        const row = annotatedRows.find(x => x.id === Number(dot.dataset.rowId));
        dot.setAttribute('r', row && row.split === 'test' ? '6' : '4.8');
      });
    });
  }

  /* ------------------------------------------------------------------------
     Dataset Table Rendering
     ------------------------------------------------------------------------ */
  function renderDatasetTable() {
    const rows = splitFilter === 'all' ? annotatedRows : annotatedRows.filter(r => r.split === splitFilter);
    document.getElementById('datasetBody').innerHTML = rows.map(r => `
      <tr>
        <td>${r.id}</td>
        <td><span class="split-tag ${r.split}">${r.split}</span></td>
        <td>${fmtNum(r.sqft)} sq ft</td>
        <td>${r.beds}</td>
        <td>${r.baths}</td>
        <td>${fmtUSD(r.price)}</td>
        <td>${fmtUSD(r.pred)}</td>
        <td style="color:${Math.abs(r.resid) > testMetrics.rmse ? '#c25e28' : '#0f4c4c'}">${r.resid >= 0 ? '+' : ''}${fmtUSD(r.resid)}</td>
      </tr>
    `).join('');
  }

  /* ------------------------------------------------------------------------
     CSV Upload Parser
     ------------------------------------------------------------------------ */
  function parseCSV(text) {
    const lines = text.trim().split(/\r?\n/).filter(Boolean);
    if (lines.length < 7) throw new Error('CSV needs at least 7 rows (including header).');
    const headers = lines[0].split(',').map(h => h.trim().replace(/^"|"$/g, '').toLowerCase());

    const findCol = patterns => headers.findIndex(h => patterns.some(re => re.test(h)));
    const iSqft = findCol([/sqft/, /sq_ft/, /grlivarea/, /living/, /area/, /size/]);
    const iBeds = findCol([/bed/, /br$/, /bedroom/]);
    const iBaths = findCol([/bath/, /wc/]);
    const iPrice = findCol([/saleprice/, /price/, /target/, /value/, /amount/]);

    if (iSqft < 0 || iBeds < 0 || iBaths < 0 || iPrice < 0) {
      throw new Error('Could not detect columns. Expected headers matching: sqft/area, bedrooms, bathrooms, price.');
    }

    const parsed = [];
    for (let i = 1; i < lines.length; i++) {
      const cols = lines[i].split(',').map(c => c.trim().replace(/^"|"$/g, ''));
      const sqft = Number(cols[iSqft]);
      const beds = Number(cols[iBeds]);
      const baths = Number(cols[iBaths]);
      const price = Number(cols[iPrice]);
      if ([sqft, beds, baths, price].every(v => Number.isFinite(v) && v > 0)) {
        parsed.push({ sqft, beds, baths, price });
      }
    }
    if (parsed.length < 6) throw new Error('Not enough valid numeric rows found after preprocessing.');
    return parsed.slice(0, 600);
  }

  /* ------------------------------------------------------------------------
     Event Listeners
     ------------------------------------------------------------------------ */
  document.getElementById('sqftInput').addEventListener('input', e => {
    state.sqft = Number(e.target.value);
    updatePrediction();
  });

  document.querySelectorAll('.step-btn').forEach(btn => {
    btn.addEventListener('click', () => {
      const key = btn.dataset.step;
      const delta = Number(btn.dataset.delta);
      const min = 1;
      const max = key === 'beds' ? 8 : 6;
      state[key] = Math.max(min, Math.min(max, Number((state[key] + delta).toFixed(1))));
      updatePrediction();
    });
  });

  document.getElementById('splitInput').addEventListener('input', e => {
    splitPct = Number(e.target.value);
    retrain();
  });

  document.getElementById('reshuffleBtn').addEventListener('click', () => {
    splitSeed = (splitSeed * 7 + 13) % 99991;
    retrain();
    showToast('Train/Test split reshuffled and model retrained');
  });

  document.getElementById('resetDataBtn').addEventListener('click', () => {
    dataset = SAMPLE_DATASET.map(r => ({ ...r }));
    datasetSource = 'Illustrative Sample Dataset';
    splitPct = 80;
    splitSeed = 42;
    document.getElementById('splitInput').value = 80;
    retrain();
    showToast('Reset to 40-row illustrative sample dataset');
  });

  document.getElementById('csvUpload').addEventListener('change', e => {
    const file = e.target.files?.[0];
    if (!file) return;
    const reader = new FileReader();
    reader.onload = () => {
      try {
        const rows = parseCSV(String(reader.result));
        dataset = rows;
        datasetSource = `Uploaded CSV (${file.name})`;
        retrain();
        showToast(`Loaded ${rows.length} rows & trained OLS model!`);
      } catch (err) {
        showToast(err.message);
      }
    };
    reader.readAsText(file);
  });

  const HOUSE_PRESETS = {
    starter: { sqft: 1100, beds: 2, baths: 1 },
    family: { sqft: 2200, beds: 3, baths: 2.5 },
    executive: { sqft: 3400, beds: 4, baths: 3.5 },
    villa: { sqft: 4400, beds: 5, baths: 4 }
  };
  document.querySelectorAll('[data-house]').forEach(btn => {
    btn.addEventListener('click', () => {
      state = { ...HOUSE_PRESETS[btn.dataset.house] };
      document.getElementById('sqftInput').value = state.sqft;
      updatePrediction();
    });
  });

  document.querySelectorAll('[data-viz]').forEach(btn => {
    btn.addEventListener('click', () => {
      document.querySelectorAll('[data-viz]').forEach(b => b.classList.remove('active'));
      btn.classList.add('active');
      activeViz = btn.dataset.viz;
      renderMainChart();
    });
  });

  document.querySelectorAll('[data-split-filter]').forEach(btn => {
    btn.addEventListener('click', () => {
      document.querySelectorAll('[data-split-filter]').forEach(b => b.classList.remove('active'));
      btn.classList.add('active');
      splitFilter = btn.dataset.splitFilter;
      renderDatasetTable();
    });
  });

  document.getElementById('addRowForm').addEventListener('submit', e => {
    e.preventDefault();
    const row = {
      sqft: Number(document.getElementById('newSqft').value),
      beds: Number(document.getElementById('newBeds').value),
      baths: Number(document.getElementById('newBaths').value),
      price: Number(document.getElementById('newPrice').value)
    };
    dataset.push(row);
    retrain();
    showToast(`Added row #${dataset.length} and retrained OLS model`);
  });

  /* ------------------------------------------------------------------------
     Workflow Explorer
     ------------------------------------------------------------------------ */
  const wfGrid = document.getElementById('workflowGrid');
  function selectWF(idx) {
    const w = WORKFLOW[idx];
    wfGrid.querySelectorAll('.wf-step').forEach((b, i) => b.classList.toggle('active', i === idx));
    document.getElementById('wfKicker').textContent = `Step ${w.num} of 10`;
    document.getElementById('wfTitle').textContent = w.title;
    document.getElementById('wfDesc').textContent = w.desc;
    document.getElementById('wfCode').textContent = w.code;
  }

  wfGrid.innerHTML = WORKFLOW.map((w, i) => `
    <button type="button" class="wf-step ${i === 0 ? 'active' : ''}" data-wf="${i}">
      <div class="wf-num">STEP ${w.num}</div>
      <div class="wf-title">${w.title}</div>
    </button>
  `).join('');

  wfGrid.querySelectorAll('.wf-step').forEach(btn => {
    btn.addEventListener('click', () => selectWF(Number(btn.dataset.wf)));
  });
  selectWF(0);

  /* Copy Python Code */
  document.getElementById('copyFullCode').addEventListener('click', async () => {
    const code = document.getElementById('fullPyCode').textContent;
    try {
      await navigator.clipboard.writeText(code);
      showToast('Python reference code copied');
    } catch {
      const ta = document.createElement('textarea');
      ta.value = code;
      document.body.appendChild(ta);
      ta.select();
      document.execCommand('copy');
      ta.remove();
      showToast('Python reference code copied');
    }
  });

  /* Header, Mobile Nav, Reveal Observer */
  const header = document.getElementById('siteHeader');
  const menuToggle = document.getElementById('menuToggle');
  const navLinks = document.getElementById('navLinks');
  window.addEventListener('scroll', () => header.classList.toggle('scrolled', window.scrollY > 20), { passive: true });
  menuToggle.addEventListener('click', () => {
    const open = navLinks.classList.toggle('open');
    menuToggle.setAttribute('aria-expanded', String(open));
  });
  navLinks.querySelectorAll('a').forEach(a => a.addEventListener('click', () => {
    navLinks.classList.remove('open');
    menuToggle.setAttribute('aria-expanded', 'false');
  }));

  const io = new IntersectionObserver(entries => {
    entries.forEach(en => {
      if (en.isIntersecting) { en.target.classList.add('visible'); io.unobserve(en.target); }
    });
  }, { threshold: 0.1 });
  document.querySelectorAll('.reveal').forEach(el => io.observe(el));

  // Initial model fit!
  retrain();
})();
