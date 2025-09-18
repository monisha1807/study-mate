// static/main.js
let CURRENT_DOC_ID = null;
const uploadBtn = document.getElementById('uploadBtn');
const pdfFile = document.getElementById('pdfFile');
const uploadStatus = document.getElementById('uploadStatus');
const qaSection = document.getElementById('qaSection');
const askBtn = document.getElementById('askBtn');
const questionInput = document.getElementById('questionInput');
const answerText = document.getElementById('answerText');
const retrievedDiv = document.getElementById('retrieved');
const clearBtn = document.getElementById('clearBtn');

uploadBtn.addEventListener('click', async () => {
  if (!pdfFile.files.length) { alert('Please pick a PDF file'); return; }
  const f = pdfFile.files[0];
  uploadStatus.textContent = 'Uploading...';
  const fd = new FormData();
  fd.append('file', f);
  try {
    const res = await fetch('/upload', { method: 'POST', body: fd });
    const j = await res.json();
    if (!res.ok) {
      uploadStatus.textContent = 'Upload failed: ' + (j.error || res.statusText);
      return;
    }
    CURRENT_DOC_ID = j.doc_id;
    uploadStatus.textContent = `Indexed ${j.n_passages} passages. doc_id=${CURRENT_DOC_ID}`;
    qaSection.hidden = false;
    answerText.textContent = 'Ready — ask a question.';
    retrievedDiv.innerHTML = '';
  } catch (e) {
    uploadStatus.textContent = 'Upload error: ' + e.message;
  }
});

askBtn.addEventListener('click', async () => {
  const q = questionInput.value.trim();
  if (!q) { alert('Type a question'); return; }
  if (!CURRENT_DOC_ID) { alert('Upload a PDF first'); return; }
  answerText.textContent = 'Searching...';
  retrievedDiv.innerHTML = '';
  try {
    const res = await fetch('/ask', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ doc_id: CURRENT_DOC_ID, question: q })
    });
    const j = await res.json();
    if (!res.ok) {
      answerText.textContent = 'Error: ' + (j.error || res.statusText);
      return;
    }
    answerText.textContent = j.answer;
    retrievedDiv.innerHTML = '';
    (j.retrieved || []).forEach(r => {
      const el = document.createElement('pre');
      el.textContent = `score: ${r.score.toFixed(3)}\n${r.passage}`;
      retrievedDiv.appendChild(el);
    });
  } catch (e) {
    answerText.textContent = 'Ask error: ' + e.message;
  }
});

clearBtn.addEventListener('click', ()=> {
  questionInput.value = '';
  answerText.textContent = 'Cleared';
  retrievedDiv.innerHTML = '';
});
