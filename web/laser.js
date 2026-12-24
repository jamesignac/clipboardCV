// Keep temporary strokes outside the exported board and the saved replay.
export function setupLaser(button, layer, board, film) {
  layer.setAttribute('viewBox',board.getAttribute('viewBox'))
  let stroke = null, fade = null

  function stopFade() {
    if (!fade) return
    fade.onfinish = null
    fade.cancel()
    fade = null
  }

  function clear() {
    stopFade()
    if (stroke && layer.hasPointerCapture(stroke.id)) layer.releasePointerCapture(stroke.id)
    stroke = null
    layer.replaceChildren()
  }

  function toggle() {
    clear()
    const enabled = layer.classList.toggle('active')
    button.setAttribute('aria-pressed',String(enabled))
  }
  button.onclick = toggle
  document.addEventListener('keydown', e => {
    if (e.repeat || e.ctrlKey || e.altKey || e.metaKey || document.querySelector('dialog[open]')) return
    if (e.key==='Escape' && layer.classList.contains('active')) {
      e.preventDefault()
      toggle()
    }
    if (e.key.toLowerCase()==='l' && !e.target.closest('input,select,textarea,[contenteditable]')) toggle()
  })

  function draw(e) {
    if (stroke?.id!==e.pointerId) return
    const inverse = layer.getScreenCTM().inverse()
    const samples = e.getCoalescedEvents?.()
    for (const sample of samples?.length ? samples : [e]) {
      const {x,y} = new DOMPoint(sample.clientX,sample.clientY).matrixTransform(inverse)
      const prev = stroke.last
      if (!prev) {
        // A round, zero-length segment also makes a tap visible.
        stroke.d = `M${x} ${y}l0 0`
      } else {
        if (Math.hypot(x-prev.x,y-prev.y)<.1) continue
        stroke.d += `Q${prev.x} ${prev.y} ${(prev.x+x)/2} ${(prev.y+y)/2}`
      }
      stroke.last = {x,y}
    }
    const {x,y} = stroke.last
    for (const path of stroke.group.children) path.setAttribute('d',stroke.d+`L${x} ${y}`)
  }

  layer.onpointerdown = e => {
    if (stroke || e.button!==0 || !e.isPrimary) return
    e.preventDefault()
    // A finished animation can still be waiting for its finish event.
    if (fade?.playState==='finished') clear()
    else stopFade()
    layer.setPointerCapture(e.pointerId)
    const group = document.createElementNS(layer.namespaceURI,'g')
    group.innerHTML = '<path/><path/>'
    layer.append(group)
    stroke = {id:e.pointerId,group}
    draw(e)
  }
  layer.onpointermove = draw
  function finish(e) {
    if (stroke?.id!==e.pointerId) return
    if (e.type==='pointerup') draw(e)
    stroke = null
    fade = layer.animate([{opacity:1},{opacity:0}],{delay:650,duration:650,fill:'forwards'})
    fade.onfinish = clear
  }
  layer.onpointerup = layer.onpointercancel = layer.onlostpointercapture = finish
  window.addEventListener('blur',clear)
  film.addEventListener('seeking',clear)
  film.addEventListener('emptied',clear)
}
