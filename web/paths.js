import {frameAt} from './court.js'

const distance = (a,b) => Math.hypot(a[0]-b[0],a[1]-b[1])
const observed = (f,id) => f.players.find(p=>p.id===id && p.xy && !p.estimated)
const continuous = (a,b) => a.shot===b.shot && b.t-a.t<=.25

// A thin white edge keeps the dots visible across painted lines and in SVG exports.
function dots(points,color,width,spacing,offset=0) {
  const shape = `points="${points.join(' ')}" fill="none" stroke-linecap="round" stroke-dasharray=".01 ${spacing}" stroke-dashoffset="${offset}"`
  return `<polyline ${shape} stroke="white" stroke-width="${width+.24}"/>
    <polyline ${shape} stroke="${color}" stroke-width="${width}"/>`
}

// Match the marker's interpolation for manually entered times between samples.
function position(frames,id,time) {
  const i = frameAt(frames,time), f = frames[i], next = frames[i+1]
  const p = observed(f,id)
  if (!p || !next || time===f.t || !continuous(f,next)) return p?.xy
  const q = observed(next,id)
  if (!q || q.team!==p.team) return p.xy
  return p.xy.map((v,k)=>v+(q.xy[k]-v)*(time-f.t)/(next.t-f.t))
}

export function passTrace({frames,offense},event) {
  const [from,to] = event.actors
  const start = event.start, first = frameAt(frames,start)
  const passer = observed(frames[first],from)
  if (!passer || !to || from===to || event.end<=start) return null
  let end = event.end
  for (let i=first; i<frames.length && frames[i].t<=end; i++) {
    const f = frames[i]
    if (i>first && !continuous(frames[i-1],f)) return null
    const team = offense ?? f.offense
    if (team!=null && team!==passer.team) return null
    // Suggested passes may end at a later confirmation of control.
    // Keep explicit timing when a coach has edited the action.
    if (event.source!=='manual' && f.t>start && f.handler===to && !f.inferred) {
      end = f.t
      break
    }
  }
  if (observed(frames[frameAt(frames,end)],to)?.team!==passer.team) return null
  const a = position(frames,from,start), b = position(frames,to,end)
  const line = dots([a,b],'#cb4a05',.72,1.42)
  return {end, draw(time) {
    const progress = (time-start)/(end-start)
    const [x,y] = a.map((v,k)=>v+(b[k]-v)*progress)
    return `<g class="pass-path"><title>Pass #${from} to #${to} · Estimated flight</title>
      ${line}
      <circle cx="${x}" cy="${y}" r=".82" fill="#ee6609" stroke="white" stroke-width=".25"/></g>`
  }}
}

// Precompute from the reviewed tracks so seeking, edits and undo all draw the same play.
export function movementPaths({frames,events,offense}) {
  const routes = frames.map(()=>[])
  const actions = frames.map(()=>new Set())
  for (const event of events) {
    if (!['screen','drive','cut'].includes(event.kind)) continue
    const id = event.actors[event.kind==='screen' ? 1 : 0]
    const start = frameAt(frames,event.start)
    for (let i=start; i<frames.length && frames[i].t<=event.end && frames[i].shot===frames[start].shot; i++) {
      actions[i].add(id)
    }
  }
  const tracks = new Map()
  for (const [i,f] of frames.entries()) {
    for (const p of f.players) {
      if (!p.xy || p.estimated || p.team!==(offense ?? f.offense)) continue
      if (!tracks.has(p.id)) tracks.set(p.id,[])
      tracks.get(p.id)[i] = p
    }
  }
  for (const [id,track] of tracks) {
    const moving = new Set()
    for (const [i,p] of track.entries()) {
      if (!p) continue
      let length = 0, steps = 0, tagged = actions[i].has(id)
      for (let j=i+1; j<track.length && frames[j].t-frames[i].t<=1.25; j++) {
        if (!track[j] || track[j].team!==p.team || !continuous(frames[j-1],frames[j])) break
        const step = distance(track[j-1].xy,track[j].xy)
        // Break on a tracking jump. A single outlier or back-and-forth jitter is not a run.
        if (step>32*(frames[j].t-frames[j-1].t)+.5) break
        if (j===i+1 && step<.3) break
        length += step
        if (step>=.3) steps++
        tagged ||= actions[j].has(id)
        const gain = distance(p.xy,track[j].xy)
        if (step<.3 || steps<3 || gain<(tagged ? 3.5 : 8) || gain<length*.55) continue
        for (let k=i; k<j; k++) moving.add(k)
      }
    }
    // Each marked interval joins two consecutive observed positions. Keep a
    // short section ahead of the circle and the part it has just traveled.
    const traveled = []
    for (const i of moving) {
      // Keep the same dots fixed to the floor as the start of the window advances.
      traveled[i+1] = (traveled[i] ?? 0)+distance(track[i].xy,track[i+1].xy)
      let left = i, right = i+1
      while (moving.has(left-1) && frames[i].t-frames[left-1].t<=1.25) left--
      while (moving.has(right) && frames[right+1].t-frames[i].t<=1) right++
      const points = track.slice(left,right+1).map(p=>p.xy)
      routes[i].push(`<g class="movement-path" data-track="${id}"><title>Movement · #${id}</title>
        ${dots(points,'#145fcb',.56,1.16,traveled[left])}</g>`)
    }
  }
  return routes.map(lines=>lines.join(''))
}
