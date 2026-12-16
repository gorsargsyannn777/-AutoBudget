const byId = id => document.getElementById(id);
const usd = value => new Intl.NumberFormat('en-US', {style:'currency', currency:'USD', maximumFractionDigits:0}).format(value);
const importUsd = new Intl.NumberFormat('en-US', {style:'currency', currency:'USD'});
const amd = value => new Intl.NumberFormat('en-US', {maximumFractionDigits:0}).format(value) + ' AMD';
const tabNames = ['auction', 'import', 'damage'];
let vehicles = {};
let lastEstimate;

function activate(name) {
  for (const item of tabNames) {
    const selected = item === name;
    byId(item).hidden = !selected;
    const button = byId('tab-' + item);
    button.setAttribute('aria-selected', String(selected));
    button.tabIndex = selected ? 0 : -1;
  }
}

document.querySelectorAll('[data-tab]').forEach(button => button.addEventListener('click', () => {
  activate(button.dataset.tab);
}));
document.querySelector('.tabs').addEventListener('keydown', event => {
  const index = tabNames.indexOf(event.target.dataset.tab);
  if (index < 0) return;
  const steps = {ArrowLeft: (index + 2) % 3, ArrowRight: (index + 1) % 3, Home: 0, End: 2};
  if (!(event.key in steps)) return;
  event.preventDefault();
  const name = tabNames[steps[event.key]];
  activate(name);
  byId('tab-' + name).focus();
});

async function api(path, payload) {
  const options = payload instanceof FormData ? {method:'POST', body:payload} :
    payload ? {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(payload)} : {};
  const response = await fetch('/api/' + path, options);
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || 'Something went wrong.');
  return data;
}

const label = value => value.replace(/\b\p{L}/gu, first => first.toUpperCase());
const normalized = value => value.trim().toLowerCase().replace(/\s+/g, ' ');
function setOptions(id, values) {
  byId(id).replaceChildren(...values.sort().map(value => new Option(label(value), value)));
}

function syncModels() {
  // Separate input forms share the model suggestions for the most recent make field.
  const source = document.activeElement?.name === 'make' ? document.activeElement : byId('make');
  setOptions('models', Object.keys(vehicles[normalized(source.value)] || {}));
}
document.querySelectorAll('input[name=make]').forEach(input => {
  input.addEventListener('input', syncModels);
  input.addEventListener('focus', syncModels);
});

function renderReport(report) {
  if (!report) return;
  byId('model-report').hidden = false;
  byId('model-note').textContent =
    report.winner + ' selected by validation MAE and RMSE. Held-out test MAE ' + usd(report.test_mae) +
    ' · RMSE ' + usd(report.test_rmse) + ' · R² ' + report.test_r2.toFixed(2);
  byId('models-table').replaceChildren(...report.validation.map(item => {
    const row = document.createElement('tr');
    [item.model, usd(item.mae), usd(item.rmse)].forEach(value => row.insertCell().textContent = value);
    return row;
  }));
}

api('status').then(status => {
  vehicles = status.vehicles;
  for (const key of ['damage','location']) {
    const choices = status.choices?.[key] || [];
    byId('bid-'+key).replaceChildren(new Option(choices.length ? 'Choose…' : 'Requires trained model',''), ...choices.map(v=>new Option(v.toUpperCase(),v)));
  }
  setOptions('makes', Object.keys(vehicles));
  byId('mode').textContent = status.auction ? 'Auction model ready · '+Object.keys(vehicles).length+' makes' : 'Auction model needs sales data';
  renderReport(status.report);
  byId('damage-privacy').hidden = !(status.damage && status.damage_provider === 'roboflow');
  if (!status.damage) byId('damage-note').textContent =
    'Photo analysis is unavailable until the model service is connected.';
}).catch(() => {
  byId('mode').textContent = 'Start the Python server to use the tools';
});

function handle(formId, noteId, callback) {
  byId(formId).addEventListener('submit', async event => {
    event.preventDefault();
    const form = event.currentTarget;
    const button = form.querySelector('button[type=submit], button:not([type])');
    const note = byId(noteId);
    button.disabled = true;
    note.classList.remove('error');
    note.textContent = 'Calculating…';
    try {
      await callback(new FormData(form));
    } catch (error) {
      note.textContent = error.message;
      note.classList.add('error');
    } finally {
      button.disabled = false;
    }
  });
}

handle('auction-form', 'auction-note', async form => {
  byId('auction-feedback').hidden = false;
  byId('auction-amount').hidden = true;
  byId('send-price').hidden = true;
  const result = await api('auction', Object.fromEntries(form));
  lastEstimate = result.price_usd;
  byId('auction-amount').textContent = usd(result.price_usd);
  byId('auction-amount').hidden = false;
  byId('auction-note').textContent = 'Estimated range '+usd(result.low)+' – '+usd(result.high)+' (overall test coverage '+Math.round(result.report.coverage*100)+'%). '+result.matching_sales + ' matching training sales across supported years; ' +
    result.exact_year_sales + ' from this year. Auction fees billed separately.';
  if (result.matching_sales < 30) byId('auction-note').textContent += ' Limited sales history for this model and auction. Verify with comparable sales.';
  byId('send-price').hidden = false;
  const damageForm = byId('damage-form');
  for (const key of ['make', 'model', 'year']) damageForm.elements[key].value = form.get(key);
  renderReport(result.report);
});
byId('auction-form').addEventListener('input',()=>{byId('auction-feedback').hidden=true; byId('send-price').hidden=true;});
byId('send-price').addEventListener('click', () => {
  const importForm = byId('import-form');
  importForm.elements.bid.value = lastEstimate;
  importForm.elements.shipping_auction.value = byId('auction-form').elements.auction.value;
  updateShippingLocations();
  refreshShippingQuote();
  activate('import');
  importForm.elements.fees.focus();
});

const importFields = byId('import-form').elements;
const shippingInput = importFields.shipping;
const shippingNote = byId('shipping-note');
let shippingLocations = {};
let quoteRequest = 0;
let automaticShipping = false;

function updateShippingLocations() {
  const select = importFields.shipping_yard;
  const selected = select.value;
  const yards = shippingLocations[importFields.shipping_auction.value] || [];
  const groups = new Map();
  for (const yard of yards) {
    const state = yard.slice(0, 2);
    if (!groups.has(state)) {
      const group = document.createElement('optgroup');
      group.label = state;
      groups.set(state, group);
    }
    groups.get(state).append(new Option(yard));
  }
  select.replaceChildren(new Option('Select an auction location', ''), ...groups.values(), new Option('Other', 'other'));
  if (selected === 'other' || yards.includes(selected)) select.value = selected;
  syncCustomYard();
}

function syncCustomYard() {
  const custom = importFields.shipping_yard.value === 'other';
  byId('custom-yard').hidden = !custom;
  importFields.custom_auction_location.disabled = !custom;
}

function auctionLocation() {
  return importFields.shipping_yard.value === 'other'
    ? importFields.custom_auction_location.value.trim()
    : importFields.shipping_yard.value;
}

async function refreshShippingQuote() {
  const requestId = ++quoteRequest;
  const location = auctionLocation();
  automaticShipping = false;
  shippingInput.value = '';
  if (!location) {
    shippingNote.textContent = 'Select an auction location to look up shipping.';
    return;
  }
  shippingNote.textContent = 'Looking up shipping…';
  try {
    const quote = await api('shipping/quote', {
      shipping_auction: importFields.shipping_auction.value,
      auction_location: location,
      shipping_vehicle: importFields.shipping_vehicle.value,
    });
    if (requestId !== quoteRequest) return;
    if (quote.shipping_usd === null) {
      shippingNote.textContent = 'No saved rate for this route. Enter a shipping quote if you have one.';
      return;
    }
    shippingInput.value = quote.shipping_usd;
    automaticShipping = true;
    shippingNote.textContent = {
      location_rate: 'Auto-filled from the auction-yard rate.',
      state_rate: 'Auto-filled from the statewide estimate.',
      carmark_reference: 'CarMark reference estimate · checked 9 Dec 2026.',
    }[quote.shipping_source];
  } catch (error) {
    if (requestId === quoteRequest) shippingNote.textContent = error.message;
  }
}

api('shipping/locations').then(locations => {
  shippingLocations = locations;
  updateShippingLocations();
}).catch(() => {
  shippingNote.textContent = 'Locations are unavailable. Choose Other to enter the state and yard.';
});

byId('import-form').querySelectorAll('[name=shipping_auction]').forEach(choice => choice.addEventListener('change', () => {
  updateShippingLocations();
  refreshShippingQuote();
}));
function syncCarFields() {
  const motorcycle = importFields.shipping_vehicle.value === 'motorcycle';
  byId('import-form').querySelectorAll('[data-car-field]').forEach(field => {
    field.hidden = motorcycle;
    field.querySelector('input, select').disabled = motorcycle;
  });
}
importFields.shipping_vehicle.addEventListener('change', () => {
  syncCarFields();
  refreshShippingQuote();
});
syncCarFields();
importFields.shipping_yard.addEventListener('change', () => {
  syncCustomYard();
  refreshShippingQuote();
});
importFields.custom_auction_location.addEventListener('input', () => {
  ++quoteRequest;
  automaticShipping = false;
  shippingInput.value = '';
  shippingNote.textContent = 'Enter the state and auction yard.';
});
importFields.custom_auction_location.addEventListener('change', refreshShippingQuote);
shippingInput.addEventListener('input', () => {
  ++quoteRequest;
  automaticShipping = false;
  shippingNote.textContent = shippingInput.value ? 'Using your shipping quote.' : '';
});

const yerevanDate = new Intl.DateTimeFormat('sv-SE', {
  timeZone: 'Asia/Yerevan', year: 'numeric', month: '2-digit', day: '2-digit',
});
importFields.production_date.addEventListener('input', () => {
  const age = byId('import-age');
  const match = /^(\d{4})(?:-(\d{2})(?:-(\d{2}))?)?$/.exec(importFields.production_date.value.trim());
  age.value = '';
  if (!match) return;
  const year = Number(match[1]);
  const month = Number(match[2] || 7);
  const day = Number(match[3] || (match[2] ? 15 : 1));
  const produced = new Date(Date.UTC(year, month - 1, day));
  const today = yerevanDate.format(new Date());
  if (year < 1950 || produced.getUTCMonth() !== month - 1 || produced.getUTCDate() !== day ||
      produced.toISOString().slice(0, 10) > today) return;
  const anniversary = years => {
    const lastDay = new Date(Date.UTC(year + years, month, 0)).getUTCDate();
    return new Date(Date.UTC(year + years, month - 1, Math.min(day, lastDay))).toISOString().slice(0, 10);
  };
  age.value = today <= anniversary(3) ? 'Up to 3 years' : today <= anniversary(5) ? '3–5 years' : 'Over 5 years';
});

function renderImportCosts(targetId, result, items) {
  const rows = Object.entries(items).map(([key, label]) => {
    const row = document.createElement('div');
    const title = document.createElement('dt');
    const cost = document.createElement('dd');
    title.textContent = label;
    const amount = result[key + '_usd'];
    cost.textContent = amount === null ? 'Not entered' : importUsd.format(amount);
    row.append(title, cost);
    return row;
  });
  byId(targetId).replaceChildren(...rows);
}

handle('import-form', 'import-note', async form => {
  byId('import-feedback').hidden = false;
  byId('import-totals').hidden = true;
  if (automaticShipping) form.delete('shipping');
  form.set('auction_location', auctionLocation());
  form.delete('shipping_yard');
  form.delete('custom_auction_location');
  const payload = Object.fromEntries(form);
  if (payload.production_date) payload.production_date = payload.production_date.trim();
  const result = await api('import', payload);
  const hasUnknown = ['fees', 'shipping'].some(key => result[key + '_usd'] === null);
  byId('import-subtotal-label').textContent = hasUnknown ? 'Known costs before customs' : 'Total before customs';
  byId('import-label').textContent = hasUnknown ? 'Known costs including customs' : 'Estimated total including customs';
  byId('import-before-customs').textContent = importUsd.format(result.pre_customs_usd);
  byId('import-amount').textContent = importUsd.format(result.total_usd);

  const purchase = {bid:'Winning bid', fees:'Auction fees', shipping:'Shipping'};
  if (result.broker_usd !== null) purchase.broker = 'Service or broker fee';
  if (result.insurance_included) purchase.insurance = 'Insurance';
  renderImportCosts('breakdown', result, purchase);
  byId('import-customs').hidden = result.duty_usd === null;
  renderImportCosts('customs-breakdown', result, {
    duty:'Unified customs payment',
    environmental:'Environmental tax'
  });

  const shippingNote = {
    manual: 'Shipping uses your quote.',
    location_rate: 'Shipping uses the saved auction-yard rate.',
    state_rate: 'Shipping uses the saved statewide estimate.',
    carmark_reference: 'Shipping uses a CarMark reference estimate checked 9 Dec 2026.',
  }[result.shipping_source] || 'Enter a shipping quote to include the cost for this route.';
  const exchangeNote = result.exchange_date ? 'CBA exchange rates dated ' + result.exchange_date + '. ' : '';
  byId('import-note').textContent = exchangeNote + shippingNote +
    (hasUnknown ? ' Missing costs are excluded.' : '') +
    (result.duty_usd === null ? ' Motorcycle customs are unavailable.' : '');
  byId('import-totals').hidden = false;
});

let previewUrl;
const preview = byId('photo-preview');
byId('damage-form').elements.image.addEventListener('change', event => {
  if (previewUrl) URL.revokeObjectURL(previewUrl);
  const file = event.target.files[0];
  previewUrl = file ? URL.createObjectURL(file) : null;
  if (previewUrl) preview.src = previewUrl;
  preview.alt = 'Selected vehicle photo';
  preview.hidden = !previewUrl;
  byId('part-results').replaceChildren();
});

function safeUrl(raw) {
  try {
    const url = new URL(raw);
    return ['https:', 'http:'].includes(url.protocol) ? url.href : null;
  } catch { return null; }
}

handle('damage-form', 'damage-note', async form => {
  byId('part-results').replaceChildren();
  const result = await api('damage', form);
  if (result.annotated_image && /^[A-Za-z0-9+/=]+$/.test(result.annotated_image)) {
    preview.src = 'data:image/jpeg;base64,' + result.annotated_image;
    preview.alt = 'Vehicle photo with model annotations';
    preview.hidden = false;
  }
  byId('damage-note').textContent = result.warning || (result.parts.length ?
    'Review detected damage and verify compatibility before ordering.' : 'No damage was confidently matched to a visible part.');
  for (const part of result.parts) {
    const section = document.createElement('section');
    section.className = 'part';
    const title = document.createElement('strong');
    title.textContent = label(part.part.replaceAll('_', ' ')) + (part.damage.length ? ' · ' + part.damage.join(', ') : '');
    section.append(title);
    if (!part.offers.length) {
      const missing = document.createElement('p');
      missing.textContent = 'No matching local offers in the parts dataset.';
      section.append(missing);
    }
    for (const offer of part.offers) {
      const row = document.createElement('div');
      row.className = 'offer';
      const photo = safeUrl(offer.image_url);
      if (photo) {
        const image = document.createElement('img');
        image.src = photo;
        image.alt = part.part + ' listing photo';
        image.loading = 'lazy';
        row.append(image);
      }
      const source = safeUrl(offer.source_url);
      const price = document.createElement(source ? 'a' : 'span');
      if (source) Object.assign(price, {href:source, target:'_blank', rel:'noopener'});
      price.textContent = amd(offer.price_amd) + (offer.condition ? ' · ' + offer.condition : '');
      row.append(price);
      section.append(row);
    }
    byId('part-results').append(section);
  }
});

const heroVideo = byId('hero-video');
const motionButton = byId('hero-motion');
const motionPreference = window.matchMedia('(prefers-reduced-motion: reduce)');

function updateMotionButton() {
  motionButton.textContent = heroVideo.paused ? 'Play background' : 'Pause background';
}
heroVideo.addEventListener('play', updateMotionButton);
heroVideo.addEventListener('pause', updateMotionButton);
heroVideo.addEventListener('error', () => { motionButton.hidden = true; });
motionButton.addEventListener('click', () => {
  if (heroVideo.paused) heroVideo.play().catch(updateMotionButton);
  else heroVideo.pause();
});
motionPreference.addEventListener('change', event => {
  if (event.matches) heroVideo.pause();
});
motionButton.hidden = false;
if (!motionPreference.matches) heroVideo.play().catch(updateMotionButton);
