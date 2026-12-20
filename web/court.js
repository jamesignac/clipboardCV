// All SVG units are feet. The video uses normalized image coordinates.
const blue = '#145fcb', red = '#bc302e'
const end = `
  <path fill="#be793c" fill-opacity=".17" d="M0 17h19v16H0z"/>
  <path d="M0 3H14.2A23.75 23.75 0 0 1 14.2 47H0 M0 17H19V33H0"/>
  <path d="M19 19a6 6 0 0 1 0 12"/>
  <path d="M19 31a6 6 0 0 1 0-12" stroke-dasharray="1 .85"/>
  <path d="M4 21h1.25a4 4 0 0 1 0 8H4M28 0v3M28 50v-3M7 17v-.8m3 .8v-.8m3 .8v-.8m3 .8v-.8M7 33v.8m3-.8v.8m3-.8v.8m3-.8v.8"/>
  <path stroke="#493427" stroke-width=".45" d="M4 22v6M4 25h.5"/>
  <circle cx="5.25" cy="25" r=".75" stroke="#a94720" stroke-width=".4"/>`

export function drawFloor(svg, id) {
  const strips = Array.from({length:36}, (_,i) => {
    const y = i * 1.6 - 3
    const opacity = [.04,.08,.15,.025,.07,.12,.03][i%7]
    return `<rect x="-3" y="${y}" width="100" height="1.6" fill="#fffcee" opacity="${opacity}"/>
    <path d="M-3 ${y}h100 M${i*13%24} ${y}v1.6m26 0v-1.6m26 0v1.6m26 0v-1.6" stroke="#8d6338" stroke-opacity=".12" stroke-width=".055"/>`
  }).join('')
  svg.innerHTML = `<defs><linearGradient id="${id}" x2="0" y2="1">
    <stop stop-color="#eed0a7"/><stop offset=".5" stop-color="#f6dbb1"/><stop offset="1" stop-color="#e9c699"/></linearGradient></defs>
    <rect x="-4" y="-4" width="102" height="58" fill="url(#${id})"/>${strips}
    <g stroke="#805b39" stroke-width=".26" stroke-linejoin="round" fill="none">
      <rect width="94" height="50"/><path d="M47 0v50"/>
      <circle cx="47" cy="25" r="6"/><circle cx="47" cy="25" r="2"/>
      ${end}<g transform="translate(94 0) scale(-1 1)">${end}</g>
    </g>`
}

export function frameAt(frames, time) {
  let lo = 0, hi = frames.length
  while (lo + 1 < hi) {
    const mid = (lo + hi) >> 1
    if (frames[mid].t <= time) lo = mid
    else hi = mid
  }
  return lo
}

function marker(p, xy, offense, handler, inferred, selected) {
  const attacking = p.team === offense
  const ring = handler === p.id
  const color = attacking ? blue : red
  return `<g data-id="${p.id}" transform="translate(${xy.join(' ')})" opacity="${p.estimated ? .45 : 1}">
    <title>Track ${p.id}${ring ? ' · handler' : ''}</title>
    ${selected === p.id ? '<circle r="2.7" stroke="#152637" stroke-width=".3" fill="none" stroke-dasharray=".55 .45"/>' : ''}
    ${ring ? `<circle r="2.2" stroke="#ee7900" stroke-width=".5" fill="none" stroke-dasharray="${inferred ? '.8 .35':'none'}"/>` : ''}
    ${attacking ? `<circle r="1.72" stroke="white" stroke-width=".22" fill="${color}"/>` :
      `<path stroke-linecap="round" stroke="white" stroke-width="1.65" d="M-1.16-1.16l2.32 2.32m0-2.32l-2.32 2.32"/>
       <path stroke-linecap="round" stroke="${color}" stroke-width="1.2" d="M-1.16-1.16l2.32 2.32m0-2.32l-2.32 2.32"/>`}
    <text x="${attacking ? 0 : 1.95}" y="${attacking ? .65 : -1.45}" font-family="Arial,sans-serif"
      font-weight="700" font-size="1.95" text-anchor="middle" fill="${attacking?'white':'#761d20'}"
      stroke="#fff2da" stroke-width="${attacking?0:.48}" paint-order="stroke">${p.id}</text></g>`
}

export function initCourt(board, overlay) {
  drawFloor(board, 'wood')
  board.insertAdjacentHTML('beforeend','<g id="paths"></g><g id="markers"></g>')
  const paths = board.querySelector('#paths'), markers = board.querySelector('#markers')
  let last
  return ({frames, offense}, time, index, selected, trails, labels) => {
    const f = frames[index], next = frames[index+1]
    const blend = next && next.shot === f.shot ? (time-f.t)/(next.t-f.t) : 0
    const elements = [], lines = [], tags = []
    const mix = (a,b) => b && blend ? a.map((v,i) => v+(b[i]-v)*blend) : a
    const team = offense ?? f.offense
    for (const p of f.players) {
      const q = blend ? next.players.find(player => player.id === p.id) : null
      if (p.xy) {
        const xy = mix(p.xy, q?.xy)
        elements.push(marker(p,xy,team,f.handler,f.inferred,selected))
        if (trails) {
          const points = [xy]
          for (let j = index - 1; j >= 0 && f.t - frames[j].t <= .875; j--) {
            if (frames[j].shot !== f.shot) break
            const pos = frames[j].players.find(x => x.id === p.id)?.xy
            if (!pos) break
            points.push(pos)
          }
          if (points.length > 1) lines.push(`<polyline points="${points.join(' ')}" fill="none" stroke="${p.team===team?blue:red}" stroke-width=".4" stroke-linecap="round" opacity=".55"/>`)
        }
      }
      if (p.box && labels) {
        const [x,y,r] = mix(p.box,q?.box)
        tags.push(`<button tabindex="-1" aria-label="Track ${p.id}" data-id="${p.id}" class="pip ${p.team===team?'':'def'} ${selected===p.id?'active':''} ${f.handler===p.id?'has':''}" style="left:${(x+r)*50}%;top:${Math.max(8,y*100-1)}%">${p.id}</button>`)
      }
    }
    markers.innerHTML = elements.join('')
    paths.innerHTML = lines.join('')
    overlay.innerHTML = tags.join('')
    if (last !== f) {
      document.querySelector('#missing').hidden = !!f.matrix
      document.querySelector('#players-count').textContent = `${elements.length} mapped · ${f.players.filter(p=>!p.estimated).length} detected`
      last = f
    }
  }
}
