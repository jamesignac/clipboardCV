export const $ = id => document.getElementById(id)
export const film = document.querySelector('video')
export const clock = s => `${Math.floor(s/60)}:${(Math.floor(s*10)%600/10).toFixed(1).padStart(4,'0')}`
export const capitalize = s => s[0].toUpperCase()+s.slice(1)

const icons = {
  upload:'M12 16V3m-5 5 5-5 5 5M4 15v5h16v-5',
  download:'M12 3v13m-5-5 5 5 5-5M4 16v5h16v-5',
  aim:'M12 2v5m0 10v5M2 12h5m10 0h5M20 12a8 8 0 1 1-16 0 8 8 0 0 1 16 0',
  undo:'M4 10h10a6 6 0 0 1 0 12H9M9 5l-5 5 5 5',
  play:'M7 4l12 8-12 8z', pause:'M7 5h3v14H7zM15 5h3v14h-3z',
  prev:'M6 5v14M18 5 8 12l10 7z', next:'M18 5v14M6 5l10 7-10 7z',
  film:'M3 4h18v16H3zM7 4v16M17 4v16M3 9h4m10 0h4M3 15h4m10 0h4',
  court:'M2 5h20v14H2zM12 5v14M2 9h4v6H2m20-6h-4v6h4M15 12a3 3 0 1 1-6 0 3 3 0 1 1 6 0',
  expand:'M9 4H4v5m11-5h5v5M4 15v5h5m11-5v5h-5',
  restore:'M4 9h5V4m6 0v5h5M4 15h5v5m6 0v-5h5',
  edit:'m4 16 12-12 4 4L8 20H4zM14 6l4 4', plus:'M5 12h14M12 5v14'
}
export function icon(name) {
  return `<svg aria-hidden="true" width="18" height="18" viewBox="0 0 24 24" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round" fill="${['play','pause'].includes(name)?'currentColor':'none'}"><path d="${icons[name]}"/></svg>`
}
for (const i of document.querySelectorAll('[data-icon]')) i.innerHTML = icon(i.dataset.icon)
for (const b of document.querySelectorAll('[data-close]')) b.onclick = () => b.closest('dialog').close()

export function notice(text='') {
  $('notice').hidden = !text
  $('notice').textContent = text
}
export async function request(url, options) {
  const response = await fetch(url, options)
  const result = await response.json()
  if (!response.ok) throw Error(typeof result.detail === 'string' ? result.detail : 'Unable to apply this change.')
  return result
}
export function options(el, ids, value, empty) {
  const list = ids.map(id => new Option(`Track ${id}`, id))
  if (empty) list.unshift(new Option(empty, ''))
  el.replaceChildren(...list)
  if (list.some(o => o.value === String(value ?? ''))) el.value = value ?? ''
}
export function saveFile(data, name, type) {
  const url = URL.createObjectURL(new Blob([data],{type}))
  const a = document.createElement('a')
  a.href = url
  a.download = name
  a.click()
  setTimeout(() => URL.revokeObjectURL(url), 10000)
}
// Older saved clips only include the handler. Keep their shot-level fallback.
export function shotOffense(frames) {
  if (frames.some(f => Object.hasOwn(f,'offense'))) return
  const votes = new Map()
  for (const f of frames) {
    if (!votes.has(f.shot)) votes.set(f.shot, [0,0])
    const p = f.players.find(p => p.id === f.handler)
    if (p) votes.get(f.shot)[p.team]++
  }
  for (const f of frames) {
    const [light,dark] = votes.get(f.shot)
    f.offense = dark > light ? 1 : 0
  }
}
export function upload(open) {
  const dialog = $('working'), file = $('file')
  let cancel
  $('upload').onclick = $('browse').onclick = () => file.click()
  $('cancel').onclick = () => cancel?.abort()
  dialog.oncancel = e => { e.preventDefault(); cancel?.abort() }
  file.onchange = async () => {
    const clip = file.files[0]
    if (!clip) return
    file.value = ''
    film.pause()
    if (clip.size > 250*1024*1024 || !clip.size) return notice('Choose a non-empty video up to 250 MB.')
    const body = new FormData()
    body.append('clip',clip)
    const progress = dialog.querySelector('progress')
    progress.removeAttribute('value')
    $('step').textContent = 'Uploading to the local server…'
    dialog.showModal()
    cancel = new AbortController()
    const {signal} = cancel
    let url
    try {
      const result = await request('/api/clips', {method:'POST',body})
      url = '/api/clips/'+result.id
      while (!signal.aborted) {
        const status = await request(url,{signal})
        if (status.state === 'error') throw Error(status.message)
        if (status.state === 'ready') {
          await open(url, clip.name, signal)
          return
        }
        progress.value = status.progress
        const step = progress.value < 5 ? 'Preparing video' : progress.value < 94 ? 'Detecting players and court' : 'Linking tracks'
        $('step').textContent = `${step} · ${status.progress}%`
        await new Promise(resolve=>setTimeout(resolve,350))
      }
    } catch (error) {
      if (!signal.aborted) notice(error.message)
    } finally {
      if (url && signal.aborted) await fetch(url,{method:'DELETE'}).catch(()=>notice('Could not confirm cancellation.'))
      dialog.close()
    }
  }
}
