// app.js
let video = document.getElementById('webcam');
let canvas = document.getElementById('capture');
let ctx = canvas.getContext('2d');

let startBtn = document.getElementById('startBtn');
let stopBtn = document.getElementById('stopBtn');
let loadModelBtn = document.getElementById('loadModelBtn');
let modelUrlInput = document.getElementById('modelUrl');
let modelStatus = document.getElementById('modelStatus');

let predLabelEl = document.getElementById('predLabel');
let confidenceEl = document.getElementById('confidence');
let nutriContent = document.getElementById('nutriContent');
let saveBtn = document.getElementById('saveBtn');

let historyList = document.getElementById('historyList');
let clearHistoryBtn = document.getElementById('clearHistory');

let model = null;
let labels = null; // array of labels matching model outputs
let nutritionDB = {};
let running = false;
let detectInterval = null;

const DEFAULT_MODEL_URL = '/model/model.json'; // change if needed

// Load nutrition DB
fetch('nutrition.json')
  .then(r => r.json())
  .then(j => {
    nutritionDB = j;
    console.log('Nutrition DB loaded, entries:', Object.keys(nutritionDB).length);
  })
  .catch(err => console.warn('Nutrition DB load failed', err));

// --- camera ---
async function startCamera(){
  try{
    const stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: "environment" }, audio: false });
    video.srcObject = stream;
    await video.play();
    startBtn.disabled = true;
    stopBtn.disabled = false;
    running = true;
    // auto start detection if model loaded
    if(model) startDetection();
  }catch(e){
    alert('Camera access failed: ' + e.message);
  }
}
function stopCamera(){
  let s = video.srcObject;
  if(s){
    s.getTracks().forEach(t => t.stop());
    video.srcObject = null;
  }
  startBtn.disabled = false;
  stopBtn.disabled = true;
  running = false;
  stopDetection();
}

// --- model load (try graphmodel then layers) ---
async function loadModel(url){
  modelStatus.textContent = 'Loading...';
  try{
    // try graph model first
    model = await tf.loadGraphModel(url);
    modelStatus.textContent = 'GraphModel loaded';
  }catch(e1){
    try{
      model = await tf.loadLayersModel(url);
      modelStatus.textContent = 'LayersModel loaded';
    }catch(e2){
      console.error(e1, e2);
      modelStatus.textContent = 'Load failed';
      alert('Model load failed. Check console and model URL.');
      model = null;
      return;
    }
  }
  // try load labels if present (model.json "userDefinedMetadata" or separate labels.json)
  // we'll attempt labels.json in same folder
  try{
    let base = url.substring(0, url.lastIndexOf('/')+1);
    let resp = await fetch(base + 'labels.json');
    if(resp.ok){
      labels = await resp.json();
      console.log('Loaded labels.json', labels.length);
    } else {
      console.warn('labels.json not found; model output might be raw logits');
    }
  }catch(err){
    console.warn('label load error', err);
  }

  modelStatus.textContent = 'Ready';
  if(running) startDetection();
}

// --- capture & preprocess ---
function preprocessImage(videoEl, modelInputWidth=224, modelInputHeight=224){
  canvas.width = modelInputWidth;
  canvas.height = modelInputHeight;
  ctx.drawImage(videoEl, 0, 0, canvas.width, canvas.height);
  // get image tensor
  let imgData = ctx.getImageData(0,0,canvas.width, canvas.height);
  let img = tf.browser.fromPixels(imgData).toFloat();
  // normalize between -1..1 if using MobileNet style
  let offset = tf.scalar(127.5);
  let normalized = img.sub(offset).div(offset);
  let batched = normalized.expandDims(0);
  return batched;
}

// --- detect loop ---
async function detectOnce(){
  if(!model) return;
  // try to infer required input size from model
  let inputShape = null;
  try{
    // graph model
    const inNodes = model.inputs || model.signature && Object.values(model.signature).map(s=>s);
    if(model.inputs && model.inputs.length>0){
      inputShape = model.inputs[0].shape; // e.g. [null,224,224,3]
    } else if(model.outputs && model.outputs.length>0){
      // fallback
    }
  }catch(e){ console.warn('get input shape err', e) }

  let size = 224;
  if(inputShape && inputShape.length>=3 && inputShape[1]) size = inputShape[1];

  const imgTensor = preprocessImage(video, size, size);
  let preds;
  try{
    preds = await model.predict(imgTensor);
  }catch(e){
    console.error('predict error', e);
    imgTensor.dispose();
    return;
  }

  // Convert logits/tensor to array
  let data;
  if(Array.isArray(preds)){
    // multiple outputs: take first
    data = await preds[0].data();
  } else {
    // single tensor
    data = await preds.data();
  }

  imgTensor.dispose();
  if(preds && preds.dispose) preds.dispose();

  // find top1
  let topIndex = 0;
  let topVal = data[0];
  for(let i=1;i<data.length;i++){
    if(data[i] > topVal){ topVal = data[i]; topIndex = i; }
  }

  let label = (labels && labels[topIndex]) ? labels[topIndex] : `class_${topIndex}`;
  let confidence = topVal;
  // if logits -> try softmax-ish
  // if confidence suspicious (>1) we map by softmax
  if(confidence > 1.01){
    // apply softmax
    let exp = data.map(x=>Math.exp(x));
    let sum = exp.reduce((a,b)=>a+b,0);
    confidence = exp[topIndex]/sum;
  }

  // display
  predLabelEl.textContent = label;
  confidenceEl.textContent = 'Confidence: ' + (confidence*100).toFixed(1) + '%';

  // nutrition lookup - try various key forms
  let key = label.toString().trim().toLowerCase();
  if(nutritionDB[key]){
    renderNutrition(nutritionDB[key]);
    saveBtn.disabled = false;
  } else {
    // try to find best fuzzy match (simple)
    let found = null;
    for(let k in nutritionDB){
      if(k.includes(key) || key.includes(k) || k.split(' ')[0] === key.split(' ')[0]){
        found = nutritionDB[k];
        break;
      }
    }
    if(found){
      renderNutrition(found);
      saveBtn.disabled = false;
    } else {
      nutriContent.innerHTML = `<i>No nutrition data for "${label}"</i>`;
      saveBtn.disabled = true;
    }
  }

  // auto-save last prediction to session (optional)
  window.lastPrediction = { label, confidence, time: new Date().toISOString() };
}

function renderNutrition(item){
  nutriContent.innerHTML = `
    <div><strong>${item.display || 'Food'}</strong></div>
    <div>Calories: ${item.calories} kcal</div>
    <div>Protein: ${item.protein} g</div>
    <div>Carbs: ${item.carbs} g</div>
    <div>Fat: ${item.fat} g</div>
  `;
}

// start/stop detection interval
function startDetection(){
  if(detectInterval) clearInterval(detectInterval);
  detectInterval = setInterval(()=>{ if(running) detectOnce(); }, 1400); // ~0.7 fps ~ adjustable
}
function stopDetection(){
  if(detectInterval) { clearInterval(detectInterval); detectInterval = null; }
}

// --- history storage ---
function loadHistory(){
  let arr = JSON.parse(localStorage.getItem('maathu_food_history') || '[]');
  historyList.innerHTML = '';
  arr.reverse().forEach((h,i)=>{
    let li = document.createElement('li');
    li.innerHTML = `<strong>${h.label}</strong> (${new Date(h.time).toLocaleString()}) — ${Math.round(h.confidence*100)}%`;
    historyList.appendChild(li);
  });
}
function saveHistory(entry){
  let arr = JSON.parse(localStorage.getItem('maathu_food_history') || '[]');
  arr.push(entry);
  // keep last 200
  if(arr.length>200) arr = arr.slice(arr.length-200);
  localStorage.setItem('maathu_food_history', JSON.stringify(arr));
  loadHistory();
}

// handlers
startBtn.onclick = startCamera;
stopBtn.onclick = stopCamera;
loadModelBtn.onclick = async ()=> {
  let u = modelUrlInput.value.trim() || DEFAULT_MODEL_URL;
  await loadModel(u);
};

saveBtn.onclick = ()=>{
  if(window.lastPrediction){
    saveHistory(window.lastPrediction);
    alert('Saved to history');
  }
};
clearHistoryBtn.onclick = ()=>{
  if(confirm('Clear history?')){
    localStorage.removeItem('maathu_food_history');
    loadHistory();
  }
};

// auto load history on start
loadHistory();

// auto attempt to load default model (if exists)
document.addEventListener('DOMContentLoaded', ()=> {
  const tryDefault = DEFAULT_MODEL_URL;
  // do NOT auto-load model to avoid unnecessary network—user can click Load Model.
});