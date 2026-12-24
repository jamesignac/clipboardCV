import {$, clock, capitalize, film, icon, options} from './ui.js'
import {directions, screenFacing} from './court.js'
import {passTrace} from './paths.js'

export function timeline(doc, seek, update) {
  const list = $('events'), ticks = $('ticks')
  const entries = []
  list.replaceChildren()
  ticks.replaceChildren()
  $('count').textContent = doc.events.length
  if (!doc.events.length) {
    list.innerHTML = '<p class="fields">No suggested actions. Pause the film to add one.</p>'
  }
  for (const event of doc.events) {
    const row = document.createElement('div')
    row.className = 'event'
    const type = capitalize(event.kind)
    const screen = event.kind === 'screen' ? screenFacing(doc.frames,event) : null
    const arrow = screen && Number.isFinite(screen.angle) ? ' '+screen.label[0] : ''
    const outcome = event.kind === 'shot' ? capitalize(event.outcome ?? 'unknown') : ''
    const players = event.actors.map(id=>'#'+id).join(screen ? ' for ' : ' → ')
    const pass = event.kind === 'pass' ? passTrace(doc,event) : null
    entries.push({row,event,screen,pass})
    row.innerHTML = `<button class="jump"><span class="clock">${clock(event.start)}</span>
      <span class="tag ${event.kind}">${type}${arrow}</span>
      <span>${[outcome,players].filter(Boolean).join(' · ')}</span>
      <small>${event.source==='manual'?'Edited':'Suggested'}</small></button>
      <button class="edit bare" aria-label="Edit ${type} at ${clock(event.start)}">${icon('edit')}</button>`
    const jump = row.querySelector('.jump')
    jump.title = (event.evidence || type) + (screen ? ' · '+screen.label : '')
    jump.onclick = () => seek(event.start)
    row.querySelector('.edit').onclick = () => edit(doc,event,update)
    list.append(row)
    const tick = document.createElement('button')
    tick.style.left = (event.start/film.duration*100)+'%'
    tick.title = type+' · '+clock(event.start)
    tick.setAttribute('aria-label',tick.title)
    tick.onclick = jump.onclick
    ticks.append(tick)
  }
  $('add').onclick = () => edit(doc,null,update)
  return entries
}

function edit(doc,event,update) {
  film.pause()
  const dialog = $('event-dialog')
  const ids = [...new Set(doc.frames.flatMap(f => f.players.map(p => p.id)))].sort((a,b)=>a-b)
  $('event-title').textContent = event ? 'Edit action' : 'Add action'
  $('remove').hidden = !event
  $('kind').value = event?.kind ?? 'pass'
  $('start').max = $('end').max = film.duration
  $('start').value = event?.start ?? Number(film.currentTime.toFixed(3))
  $('end').value = event?.end ?? Math.min(film.duration, +$('start').value+.5)
  options($('actor'),ids,event?.actors[0],'Unassigned')
  options($('partner'),ids,event?.actors[1],'Unassigned')
  $('facing').replaceChildren(new Option('Auto · Estimate from defender',''),
    ...directions.map((label,i) => new Option(label,i*45)))
  $('facing').value = event?.screenAngle ?? ''
  $('outcome').value = event?.outcome ?? 'unknown'
  const single = () => ['drive','cut','shot'].includes($('kind').value)
  $('kind').onchange = () => {
    const screen = $('kind').value === 'screen'
    const shot = $('kind').value === 'shot'
    $('outcome-label').hidden = !shot
    $('partner-label').hidden = single()
    $('actor-name').textContent = screen ? 'Screener' : shot ? 'Shooter' : 'Player'
    $('partner-name').textContent = screen ? 'Using screen' : 'Partner'
    $('facing-label').hidden = !screen
  }
  $('kind').onchange()
  function finish(replacement) {
    const events = doc.events.filter(e => e !== event)
    if (replacement) events.push(replacement)
    update({...doc, events:events.sort((a,b)=>a.start-b.start), editedEvents:true})
    dialog.close()
  }
  $('remove').onclick = () => finish(null)
  const form = $('event-form')
  form.oninput = () => {
    $('end').setCustomValidity('')
    $('actor').setCustomValidity('')
  }
  form.oninput()
  form.onsubmit = e => {
    e.preventDefault()
    const start = +$('start').value, end = +$('end').value
    const a = $('actor').value, b = single() ? '' : $('partner').value
    if (end < start) $('end').setCustomValidity('End must be at or after start.')
    if (b && (!a || a===b)) $('actor').setCustomValidity('Choose a distinct first player.')
    if (!form.reportValidity()) return
    const action = {kind:$('kind').value,start,end,actors:[a,b].filter(Boolean).map(Number),source:'manual'}
    if (action.kind === 'screen' && $('facing').value !== '') action.screenAngle = +$('facing').value
    if (action.kind === 'shot') {
      action.outcome = $('outcome').value
      if (event?.contact >= start && event.contact <= end) action.contact = event.contact
    }
    finish(action)
  }
  dialog.showModal()
}
