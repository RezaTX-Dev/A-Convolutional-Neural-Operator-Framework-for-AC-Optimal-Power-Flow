(() => {
  'use strict';

  document.querySelectorAll('img[data-fallback]').forEach((image) => {
    image.addEventListener('error', () => {
      if (image.dataset.fallbackUsed === 'true') return;
      image.dataset.fallbackUsed = 'true';
      image.src = image.dataset.fallback;
    });
  });

  const motionButton = document.getElementById('motion-toggle');
  if (motionButton) {
    motionButton.addEventListener('click', () => {
      const paused = document.body.classList.toggle('motion-paused');
      motionButton.setAttribute('aria-pressed', String(paused));
      motionButton.textContent = paused ? 'Resume motion' : 'Pause motion';
    });
  }

  const sample = document.getElementById('sample-visual');
  const resolutionReadout = document.getElementById('resolution-readout');
  const kernelReadout = document.getElementById('kernel-readout');
  const displayScale = document.getElementById('display-scale');
  const resolutionLabels = {
    '0.5': '0.5× / coarser sample',
    '1': '1× / reference grid',
    '2': '2× / denser sample'
  };
  const kernelLabels = {
    '3': '3×3 / local neighborhood',
    '5': '5×5 / medium neighborhood',
    '7': '7×7 / wider neighborhood'
  };

  document.querySelectorAll('[data-resolution]').forEach((button) => {
    if (button.tagName !== 'BUTTON') return;
    button.addEventListener('click', () => {
      const value = button.dataset.resolution;
      if (!sample) return;
      sample.dataset.resolution = value;
      document.querySelectorAll('[data-resolution]').forEach((candidate) => {
        if (candidate.tagName === 'BUTTON') candidate.setAttribute('aria-pressed', String(candidate === button));
      });
      if (resolutionReadout) resolutionReadout.textContent = resolutionLabels[value];
      if (displayScale) displayScale.textContent = `${value}× SAMPLE`;
    });
  });

  document.querySelectorAll('[data-kernel]').forEach((button) => {
    if (button.tagName !== 'BUTTON') return;
    button.addEventListener('click', () => {
      const value = button.dataset.kernel;
      if (!sample) return;
      sample.dataset.kernel = value;
      document.querySelectorAll('[data-kernel]').forEach((candidate) => {
        if (candidate.tagName === 'BUTTON') candidate.setAttribute('aria-pressed', String(candidate === button));
      });
      if (kernelReadout) kernelReadout.textContent = kernelLabels[value];
    });
  });

  const criteria = {
    c1: {
      number: 'C1 / ACCURACY', title: 'How close is the predicted operating point?',
      question: 'Compare predicted and reference solution vectors on held-out examples. Are approximation errors reported across model families, widths and random seeds?',
      code: 'run_C1_C2 · tables 07–08 · relative error and fitted width exponent',
      caveat: 'Quick profile has only two seeds and small case14 data; the script is a proposed workflow, not evidence that any model meets an accuracy target.'
    },
    c2: {
      number: 'C2 / RESOLUTION', title: 'Does the map survive a change in sampling?',
      question: 'The routine reshapes, repeats or linearly interpolates nodewise arrays to compare 0.5×, 1× and 2× input resolutions.',
      code: 'run_C1_C2 · tables 09–10 · normalized error ratios and absolute RMSE',
      caveat: 'Array resizing is not a consistent continuous-domain representation. The procedure needs closer shape and physical-meaning review before it supports a transfer claim.'
    },
    c3: {
      number: 'C3 / CROSS-SIZE', title: 'Can a learned map move between case sizes?',
      question: 'Train on the selected base case and evaluate the resulting model on another selected PGLib case, then compare its error with the base case.',
      code: 'run_C3 · table 11 · test error divided by base-case error',
      caveat: 'The quick scale set is case14 and case118. Feature normalization, node ordering, positional coordinates and model-specific input sizes can confound this test; it is not a general topology guarantee.'
    },
    c4: {
      number: 'C4 / TOPOLOGY', title: 'What changes when network structure changes?',
      question: 'The routine selects branch outages and checks how output errors shift, with adjacency updates for graph models.',
      code: 'run_C4 · table 12 · relative RMSE under selected edge changes',
      caveat: 'For non-graph models, the code alters endpoint load features rather than passing a changed topology to the model. Treat these as a proxy perturbation, not a clean topology transfer test.'
    },
    c5: {
      number: 'C5 / REGIME', title: 'Does performance hold outside nominal loads?',
      question: 'Train with nominal and stressed conditions, then compare held-out predictions on a near-limit regime across selected perturbation levels.',
      code: 'run_C5 · table 13 · regime error ratios',
      caveat: 'Near-limit cases depend on the generator’s filtering and successful solver labels. Sample counts, feasibility selection and split design must be reported before comparing regimes.'
    },
    c6: {
      number: 'C6 / FEASIBILITY', title: 'Do outputs respect physical constraints?',
      question: 'Reconstruct voltage phasors and calculate active/reactive balance residuals, then report a feasibility fraction and residual summaries.',
      code: 'run_C6 · tables 14–15 · balance residuals and a voltage-band check',
      caveat: 'This is a partial proxy: the check uses a hard-coded voltage deviation band and does not establish every generator, branch-flow or operational constraint. A penalty is not a certificate.'
    },
    c7: {
      number: 'C7 / UNCERTAINTY', title: 'Are uncertainty estimates empirically calibrated?',
      question: 'The routine forms an ensemble across seeded fits and produces ECE, NLL and CRPS-labelled summaries.',
      code: 'run_C7 · tables 16–17 · ensemble spread and score-family outputs',
      caveat: 'The coverage comparison hard-codes accuracy to 1.0, and train/test splits vary across ensemble members. Calibration targets, aligned test examples and scoring implementation need review.'
    },
    c8: {
      number: 'C8 / LATENCY', title: 'How long does one forward pass take?',
      question: 'Warm up each model, time repeated forward calls, and record parameter counts for the selected case and device.',
      code: 'run_C8 · tables 18–19 · ms per instance and parameter count',
      caveat: 'The timed input is random noise, not a measured workload; results would depend on hardware, software, synchronization and batch policy. The helper also uses 10 features despite generated 9-feature data.'
    }
  };

  function setTabSet(buttons, selected, panel, render) {
    buttons.forEach((button) => {
      const active = button === selected;
      button.classList.toggle('is-active', active);
      button.classList.toggle('is-selected', active);
      button.setAttribute('aria-selected', String(active));
      button.tabIndex = active ? 0 : -1;
    });
    if (panel && selected) panel.setAttribute('aria-labelledby', selected.id);
    if (render) render(selected);
  }

  const criterionButtons = Array.from(document.querySelectorAll('.criterion-tab'));
  const criterionPanel = document.getElementById('criterion-panel');
  const criterionFields = {
    number: document.getElementById('criterion-number'),
    title: document.getElementById('criterion-name'),
    question: document.getElementById('criterion-question'),
    code: document.getElementById('criterion-code'),
    caveat: document.getElementById('criterion-caveat'),
    count: document.getElementById('criterion-count')
  };
  function activateCriterion(button, focus = false) {
    if (!button) return;
    const item = criteria[button.dataset.criterion];
    setTabSet(criterionButtons, button, criterionPanel, () => {
      criterionFields.number.textContent = item.number;
      criterionFields.title.textContent = item.title;
      criterionFields.question.textContent = item.question;
      criterionFields.code.textContent = item.code;
      criterionFields.caveat.textContent = item.caveat;
      criterionFields.count.textContent = button.dataset.criterion.slice(1).padStart(2, '0');
    });
    if (focus) button.focus();
  }
  criterionButtons.forEach((button, index) => {
    button.addEventListener('click', () => activateCriterion(button));
    button.addEventListener('keydown', (event) => {
      let next = index;
      if (event.key === 'ArrowDown' || event.key === 'ArrowRight') next = (index + 1) % criterionButtons.length;
      else if (event.key === 'ArrowUp' || event.key === 'ArrowLeft') next = (index - 1 + criterionButtons.length) % criterionButtons.length;
      else if (event.key === 'Home') next = 0;
      else if (event.key === 'End') next = criterionButtons.length - 1;
      else return;
      event.preventDefault();
      activateCriterion(criterionButtons[next], true);
    });
  });

  const models = {
    'MLP': ['POINTWISE BASELINE', 'Six fully connected hidden layers with GELU activations map each bus feature vector to four outputs. The declared default width is 64.', '64', 'MLP'],
    'PINN': ['PENALIZED MLP BASELINE', 'In the model factory, PINN inherits the same MLP architecture. The training path adds simple output penalties for Pg magnitude and voltage deviation; this is not a full AC-feasibility constraint formulation.', '64', 'PINN'],
    'ResNet1D': ['RESIDUAL CONVOLUTION', 'A 1×1 lifting convolution feeds eight residual blocks, each using two width-7 convolutions with GroupNorm and GELU, followed by a 1×1 projection.', '64', 'ResNet1D'],
    'U-Net': ['ENCODER—DECODER', 'A one-dimensional encoder downsamples through width-3 convolutions and max pooling, then uses transposed convolutions, a skip connection and an output projection.', '32', 'UNet1D'],
    'FNO': ['FIXED-MODE SPECTRAL', 'A one-dimensional Fourier neural operator with four spectral blocks, six retained modes per block and a parallel pointwise convolution.', '32', 'FNO1D'],
    'DeepONet': ['BRANCH + TRUNK', 'A branch network encodes the flattened bus-feature input; a trunk network encodes fixed two-coordinate bus positions. Their latent factors are combined by an inner product.', '32', 'DeepONet'],
    'Transformer1D': ['SELF-ATTENTION', 'A linear feature lift and learned positional embedding feed a three-layer Transformer encoder (four attention heads), then a linear output projection.', '32', 'Transf1D'],
    'CNO-fx': ['FIXED-WINDOW CONVOLUTION', 'Four sequential width-7 Conv1d blocks, each with GroupNorm and GELU, sit between feature-lifting and output-projection convolutions.', '32', 'CNOFixed'],
    'CNO-ms': ['MULTI-SCALE CONVOLUTION', 'Four residual multi-scale blocks run parallel width-3, width-5 and width-7 convolutions, concatenate their outputs, mix with a 1×1 convolution, normalize and apply GELU.', '32', 'CNOMulti'],
    'GNN': ['ADJACENCY MESSAGE PASSING', 'The graph model adds two adjacency-aggregated, learned message transforms to a lifted node representation, then projects to four outputs.', '64', 'GNN'],
    'GNO': ['GRAPH-KERNEL MIXING', 'A normalized adjacency aggregation is combined with a learned channel-mixing matrix between a feature lift and output projection.', '64', 'GNO']
  };
  const modelButtons = Array.from(document.querySelectorAll('.model-card'));
  const modelPanel = document.getElementById('model-panel');
  const modelFields = {
    family: document.getElementById('model-family'),
    name: document.getElementById('model-name'),
    description: document.getElementById('model-description'),
    width: document.getElementById('model-width'),
    source: document.getElementById('model-source')
  };
  function activateModel(button, focus = false) {
    if (!button) return;
    const [family, description, width, source] = models[button.dataset.model];
    setTabSet(modelButtons, button, modelPanel, () => {
      modelFields.family.textContent = family;
      modelFields.name.textContent = button.dataset.model;
      modelFields.description.textContent = description;
      modelFields.width.textContent = width;
      modelFields.source.textContent = source;
    });
    if (focus) button.focus();
  }
  modelButtons.forEach((button, index) => {
    button.addEventListener('click', () => activateModel(button));
    button.addEventListener('keydown', (event) => {
      let next = index;
      if (event.key === 'ArrowDown' || event.key === 'ArrowRight') next = (index + 1) % modelButtons.length;
      else if (event.key === 'ArrowUp' || event.key === 'ArrowLeft') next = (index - 1 + modelButtons.length) % modelButtons.length;
      else if (event.key === 'Home') next = 0;
      else if (event.key === 'End') next = modelButtons.length - 1;
      else return;
      event.preventDefault();
      activateModel(modelButtons[next], true);
    });
  });

  const railLinks = Array.from(document.querySelectorAll('.rail-link'));
  const sections = railLinks.map((link) => document.querySelector(link.getAttribute('href'))).filter(Boolean);
  if ('IntersectionObserver' in window) {
    const observer = new IntersectionObserver((entries) => {
      entries.forEach((entry) => {
        if (!entry.isIntersecting) return;
        railLinks.forEach((link) => {
          const current = link.getAttribute('href') === `#${entry.target.id}`;
          link.classList.toggle('is-current', current);
          if (current) link.setAttribute('aria-current', 'location');
          else link.removeAttribute('aria-current');
        });
      });
    }, { rootMargin: '-22% 0px -65% 0px' });
    sections.forEach((section) => observer.observe(section));
  }
})();
