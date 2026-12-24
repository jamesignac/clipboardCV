import {$, film, icon, options, clock, capitalize, notice, request, upload, saveFile, shotOffense} from './ui.js'
import {frameAt, initCourt, shotPulse, shotResultTime} from './court.js'
import {timeline} from './events.js'
import {setupCalibration} from './calibrate.js'
import {setupLaser} from './laser.js'

const paint = initCourt($('board'), $('labels-layer'))
setupLaser($('laser'), $('laser-layer'), $('board'), film)
let doc, original, selected, index = -1, url, key, previous = [], busy = false
let animation, loading = false, entries = []

function inspect(frame) {
  $('offense').options[0].textContent = frame.offense == null ? 'Auto · Unknown' :
    frame.offense === 0 ? 'Auto · Light' : 'Auto · Dark'
  const ids = frame.players.map(p=>p.id).sort((a,b)=>a-b)
  if (!ids.includes(selected)) selected = frame.handler ?? ids[0]
  options($('player'),ids,selected,ids.length ? null : 'No tracks')
  options($('handler'),ids,frame.handler,'Unknown')
  options($('other'),ids.filter(id=>id!==selected),null,'Select ID')
  $('team').value = frame.players.find(p=>p.id===selected)?.team ?? 0
  $('team').disabled = $('player').disabled = $('handler').disabled = !ids.length
  $('swap').disabled = true
  $('evidence').textContent = frame.corrected ? 'Manually corrected' : frame.handler ?
    (frame.inferred ? 'Inferred from nearby frames' : 'Estimated from ball proximity') :
    (frame.ball ? 'Ball visible, control uncertain' : 'No reliable ball detection')
  $('frame-time').textContent = frame.t.toFixed(3)+' s'
}

function render(force=false) {
  if (!doc || loading) return
  const time = film.currentTime
  const current = frameAt(doc.frames,time)
  if (force || current !== index) {
    index = current
    inspect(doc.frames[index])
  }
  const events = [], screens = new Map(), pulses = new Map()
  const showPass = $('trails').checked
  let paths = ''
  for (const {row,event,screen,pass,tentative} of entries) {
    // Keep the result text visible while the ring fades past the end of a shot.
    const pulse = event.kind === 'shot' && shotPulse(doc.frames,index,event,time)
    if (pulse) pulses.set(event.actors[0],pulse)
    const active = time >= event.start && (pass ? time < pass.end : time <= event.end)
      && (!screen || screen.shot === doc.frames[index].shot)
    row.classList.toggle('live',active)
    if (!active && !pulse) continue
    if (showPass && pass) paths += pass.draw(time)
    const label = event.kind === 'rebound' ? capitalize(event.side ?? 'unknown')+' rebound' :
      screen ? 'Screen · '+screen.label : capitalize(event.kind)
    events.push(tentative ? label+'?' : label)
    if (event.kind === 'shot' && time >= shotResultTime(event)) {
      events.push(capitalize(event.outcome ?? 'unknown'))
    }
    if (screen) screens.set(event.actors[0],screen)
  }
  const currentLabel = events.join(' · ')
  if ($('current').textContent !== currentLabel) $('current').textContent = currentLabel
  $('now').textContent = clock(time)
  $('seek').value = time
  $('seek').style.setProperty('--pct', (100*time/film.duration)+'%')
  const gaps = $('last-seen').checked ? $('gap-mode').value : 'off'
  paint(doc,time,index,selected,paths,$('labels').checked,screens,gaps,pulses)
}
function seek(time) {
  if (loading || !Number.isFinite(film.duration)) return
  film.pause()
  film.currentTime = Math.max(0, Math.min(time, film.duration))
  render(true)
}
function draw() {
  render()
  if (!film.paused) animation = requestAnimationFrame(draw)
}
function playback() {
  const paused = film.paused
  $('play').innerHTML = icon(paused?'play':'pause')
  $('play').setAttribute('aria-label',paused?'Play':'Pause')
  cancelAnimationFrame(animation)
  draw()
}
film.onplay = film.onpause = playback
film.onseeked = () => render(true)
film.onended = () => render(true)
$('play').onclick = () => film.paused ? film.play().catch(e=>notice(e.message)) : film.pause()
$('prev').onclick = () => seek(doc.frames[Math.max(0,index-1)].t)
$('next').onclick = () => seek(doc.frames[Math.min(doc.frames.length-1,index+1)].t)
$('speed').onchange = e => { film.playbackRate = parseFloat(e.target.value) }
$('loop').onchange = e => { film.loop = e.target.checked }
$('seek').oninput = e => seek(+e.target.value)
const expand = $('expand')
expand.onclick = () => {
  const expanded = document.body.classList.toggle('court-expanded')
  const label = expanded ? 'Restore split view' : 'Expand court'
  expand.setAttribute('aria-expanded',String(expanded))
  expand.setAttribute('aria-label',label)
  expand.title = label+' (F)'
  expand.innerHTML = icon(expanded ? 'restore' : 'expand')
  expand.focus({preventScroll:true})
}
for (const id of ['trails','labels','last-seen','gap-mode']) $(id).onchange = () => render()
for (const id of ['labels-layer','board']) $(id).onpointerdown = e => {
  const target = e.target.closest('[data-id]')
  if (target) {
    film.pause()
    selected = +target.dataset.id
    render(true)
  }
}
document.addEventListener('keydown', e=>{
  if (!doc || loading || busy || e.defaultPrevented || document.querySelector('dialog[open]') ||
      e.ctrlKey || e.metaKey || e.altKey) return
  if (e.key==='Escape' && document.body.classList.contains('court-expanded')) {
    expand.click()
    return
  }
  if (e.target.closest('input, select, textarea, [contenteditable]')) return
  if (e.code==='KeyF' && !e.repeat) {
    expand.click()
    return
  }
  if (e.target.closest('button, a') && e.target!==expand) return
  const id = {Space:'play',ArrowLeft:'prev',ArrowRight:'next'}[e.code]
  if (id) { e.preventDefault(); $(id).click() }
})

function refresh() {
  shotOffense(doc.frames)
  $('offense').value = doc.offense ?? ''
  $('basket').value = doc.basket ?? ''
  $('undo').disabled = !previous.length
  entries = timeline(doc,seek,update)
  render(true)
}
function update(next, remember=true) {
  if (remember) {
    previous.push(doc)
    if (previous.length>15) previous.shift()
  }
  doc = next
  refresh()
  try {
    localStorage.setItem(key, JSON.stringify(doc))
    $('save-state').textContent = 'Saved locally'
  } catch {
    $('save-state').textContent = 'Export to save'
  }
}
$('undo').onclick = () => { film.pause(); if (previous.length) update(previous.pop(),false) }
$('reset').onclick = () => {
  film.pause()
  if (confirm('Restore the original tracks and suggested actions?')) update(structuredClone(original))
}

async function review(change, calibration={}) {
  if (busy) return
  busy = true
  film.pause()
  $('workspace').inert = true
  $('upload').disabled = $('export').disabled = true
  try {
    const next = structuredClone(doc)
    change(next)
    const {frames,offense,basket} = next
    const result = await request('/api/review', {method:'POST',headers:{'Content-Type':'application/json'},
      body:JSON.stringify({frames,offense,basket,...calibration})})
    next.frames = result.frames
    // Manual event editing pins the coach's timeline, including deletions.
    if (!next.editedEvents) next.events = result.events
    update(next)
    notice(next.editedEvents ? 'Your edited action timeline was preserved. Review it after changing tracks.' : '')
  } finally {
    busy = false
    $('workspace').inert = false
    $('upload').disabled = $('export').disabled = false
  }
}
function change(fn) {
  review(fn).catch(error => { notice(error.message); refresh() })
}
setupCalibration(data => review(()=>{}, {...data,at:index}))
for (const id of ['handler','offense','basket','team','player','other']) {
  $(id).onfocus = () => film.pause()
}
$('player').onchange = e => { selected = +e.target.value; render(true) }
$('other').onchange = e => { $('swap').disabled = !e.target.value }
$('offense').onchange = e => change(next=>{ next.offense = e.target.value==='' ? null : +e.target.value })
$('basket').onchange = e => change(next=>{ next.basket = e.target.value || null })
$('handler').onchange = e => change(next=>{
  const f = next.frames[index]
  f.handler = +e.target.value || null
  f.corrected = true
  delete f.inferred
})
$('team').onchange = e => change(next=>{
  for (const f of next.frames) for (const p of f.players) if (p.id===selected) p.team = +e.target.value
})
$('swap').onclick = () => change(next=>{
  const a = selected, b = +$('other').value
  const swap = id => id===a ? b : id===b ? a : id
  const start = next.frames[index]
  const teams = new Map(start.players.map(p=>[p.id,p.team]))
  let end = start.t
  for (const f of next.frames.slice(index)) {
    if (f.shot !== start.shot) break
    end = f.t
    for (const p of f.players) {
      if (p.id!==a && p.id!==b) continue
      p.id = swap(p.id)
      p.team = teams.get(p.id)
    }
    f.handler = swap(f.handler)
  }
  for (const e of next.events) if (e.start>=start.t && e.start<=end) e.actors = e.actors.map(swap)
})
$('export').onclick = () => { film.pause(); $('download').showModal() }
$('json-export').onclick = () => {
  saveFile(JSON.stringify(doc),'clipboard-review.json','application/json')
  $('download').close()
}
$('svg-export').onclick = () => {
  const svg = $('board').cloneNode(true)
  svg.setAttribute('width',1400)
  svg.setAttribute('height',784)
  saveFile(new XMLSerializer().serializeToString(svg),'court-'+doc.frames[index].t+'.svg','image/svg+xml')
  $('download').close()
}
$('mp4-export').onclick = () => {
  const link = document.createElement('a')
  link.href = url+'/film.mp4'
  link.download = 'game-film.mp4'
  link.click()
  $('download').close()
}

async function open(path,name,signal) {
  const data = await request(path+'/tracks.json',{signal})
  film.pause()
  loading = true
  $('play').disabled = true
  const sample = path === '/api/sample'
  const text = JSON.stringify(data)
  const digest = await crypto.subtle.digest('SHA-256', new TextEncoder().encode(text))
  key = (sample ? 'clipboard:sample:' : 'clipboard:upload:')+Array.from(new Uint8Array(digest)).join('-')
  original = {...data,offense:null,basket:null,name}
  let saved
  try { saved = JSON.parse(localStorage.getItem(key)) } catch { /* Storage is optional. */ }
  doc = saved || structuredClone(original)
  url = path
  previous = []
  selected = null
  index = -1
  $('title').textContent = doc.name
  $('context').textContent = sample ? 'Sample clip' : 'Uploaded clip'
  $('source').textContent = sample ? 'NVIDIA sample footage · Local model predictions' : 'Local analysis · Predictions need review'
  $('save-state').textContent = saved ? 'Saved locally' : ''
  $('empty').hidden = true
  $('workspace').hidden = false
  notice()
  film.onloadeddata = () => {
    const ratio = film.videoWidth/film.videoHeight
    $('picture').style.aspectRatio = String(ratio)
    $('picture').style.height = ratio > 16/9 ? 'auto' : '100%'
    $('picture').style.width = ratio > 16/9 ? '100%' : 'auto'
    $('duration').textContent = clock(film.duration)
    $('seek').max = film.duration
    film.playbackRate = parseFloat($('speed').value)
    loading = false
    $('play').disabled = $('export').disabled = false
    refresh()
  }
  film.onerror = () => { notice('The film could not be opened. Upload the clip again.'); loading = false }
  film.src = path+'/film.mp4'
  history.replaceState(null,'',sample ? '/' : '/#'+path.split('/').pop())
}
async function start() {
  const token = location.hash.slice(1)
  if (/^[a-f0-9]{32}$/.test(token)) {
    try { await open('/api/clips/'+token,'Uploaded clip'); return }
    catch { history.replaceState(null,'','/') }
  }
  try { await open('/api/sample','Red vs. Blue') }
  catch { $('empty').hidden = false }
}
upload(open)
start()
