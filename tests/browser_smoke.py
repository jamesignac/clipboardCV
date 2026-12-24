"""Run with pytest tests/browser_smoke.py after tools.sample and installing Playwright + Chrome."""
import json
import socket
import threading
import time
from pathlib import Path

import pytest
import uvicorn
from playwright.sync_api import sync_playwright, expect

from backend.main import app


@pytest.fixture
def browser_page():
    errors = []
    with socket.socket() as sock, sync_playwright() as playwright:
        sock.bind(("127.0.0.1", 0))
        server = uvicorn.Server(uvicorn.Config(app, log_level="warning"))
        thread = threading.Thread(target=server.run, kwargs={"sockets":[sock]}, daemon=True)
        thread.start()
        try:
            browser = playwright.chromium.launch(channel="chrome", headless=True)
            page = browser.new_page(viewport={"width":1440, "height":960})
            page.on("pageerror", lambda error: errors.append(str(error)))
            page.on("console", lambda msg: errors.append(msg.text) if msg.type=="error" else None)
            for _ in range(100):
                if server.started:
                    break
                time.sleep(.05)
            page.goto(f"http://127.0.0.1:{sock.getsockname()[1]}/")
            yield page
            browser.close()
            assert not errors, errors
        finally:
            server.should_exit = True
            thread.join(timeout=10)


def test_replay_and_export(browser_page, tmp_path):
    page = browser_page
    expect(page.locator("#play")).to_be_enabled(timeout=5000)
    page.locator("#play").click()
    page.wait_for_function("document.querySelector('video').currentTime > 0.3")
    page.locator("#play").click()
    page.locator("#events .jump").first.click()
    expect(page.locator("#markers [data-id]")).to_have_count(10)
    page.locator("#events .edit").first.click()
    page.locator("#kind").select_option("screen")
    page.locator("#save-event").click()
    page.reload()
    expect(page.locator("#events .jump").first).to_contain_text("Screen")
    page.locator("#export").click()
    with page.expect_download() as download:
        page.locator("#json-export").click()
    path = tmp_path / "result.json"
    download.value.save_as(path)
    doc = json.loads(path.read_text())
    assert doc["events"][0]["kind"] == "screen"
    assert doc["frames"] and doc["events"][0]["source"] == "manual"
    for width in (320, 768, 1024, 1440):
        page.set_viewport_size({"width":width,"height":860})
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")


def test_shot_outcome_and_shooter(browser_page):
    page = browser_page
    frames = [dict(t=i/8, shot=0, players=[dict(id=6, team=0, xy=[30,20])])
              for i in range(8)]
    events = [dict(kind="shot", start=0, contact=.125, end=.5, actors=[], outcome="unknown",
                   source="suggested")]
    page.route("**/api/sample/tracks.json", lambda route: route.fulfill(json={"frames":frames,"events":events}))
    page.reload()
    expect(page.locator("#events .jump")).to_contain_text("Unknown")
    expect(page.locator("#current")).to_have_text("Shot")
    page.locator("#events .edit").click()
    expect(page.locator("#partner-label")).to_be_hidden()
    page.get_by_label("Shooter").select_option("6")
    page.get_by_label("Outcome").select_option("missed")
    page.locator("#save-event").click()
    page.reload()
    expect(page.locator("#events .jump")).to_contain_text("Missed · #6")
    page.locator("#next").click()
    expect(page.locator("#current")).to_contain_text("Missed")
    page.locator("#add").click()
    page.locator("#kind").select_option("shot")
    expect(page.locator("#outcome")).to_have_value("unknown")
    page.locator("#outcome").select_option("made")
    page.locator("#save-event").click()
    page.locator("#export").click()
    with page.expect_download() as download:
        page.locator("#json-export").click()
    first,second = json.loads(download.value.path().read_text())["events"]
    assert first["outcome"] == "missed" and first["contact"] == .125 and first["actors"] == [6]
    assert second["outcome"] == "made" and second["actors"] == [] and "contact" not in second


def test_rebound_steal_block_review_and_persistence(browser_page):
    page = browser_page
    expect(page.locator("#play")).to_be_enabled()
    rebound = page.locator(".event").filter(has=page.locator(".tag.rebound"))
    expect(rebound).to_contain_text("Defensive · #7")
    rebound.locator(".jump").click()
    expect(rebound.locator("small")).to_have_text("Possible")
    expect(page.locator("#current")).to_contain_text("Defensive rebound?")
    rebound.locator(".edit").click()
    page.get_by_label("Rebound type").select_option("offensive")
    page.get_by_label("Rebounder").select_option("6")
    page.locator("#save-event").click()
    for kind in ("steal","block"):
        page.locator("#add").click()
        page.locator("#kind").select_option(kind)
        expect(page.locator("#side-label")).to_be_hidden()
        page.get_by_role("combobox",name="Blocker" if kind=="block" else "Defender",exact=True).select_option("7")
        if kind=="block":
            page.get_by_label("Shooter").select_option("6")
        else:
            expect(page.locator("#partner-label")).to_be_hidden()
        page.locator("#save-event").click()
    page.reload()
    expect(rebound).to_contain_text("Offensive · #6")
    expect(rebound.locator("small")).to_have_text("Edited")
    rebound.locator(".jump").click()
    expect(page.locator("#current")).to_contain_text("Offensive rebound")
    expect(page.locator("#current")).not_to_contain_text("?")
    expect(page.locator(".jump").filter(has=page.locator(".tag.steal"))).to_contain_text("#7")
    expect(page.locator(".jump").filter(has=page.locator(".tag.block"))).to_contain_text("#7 on #6")
    saved = page.evaluate("JSON.parse(localStorage.getItem(localStorage.key(0))).events")
    assert [(e['kind'],e['actors']) for e in saved if e['source']=='manual'] == [
        ('rebound',[6]),('steal',[7]),('block',[7,6])]


def test_corrections_and_recalibration(browser_page):
    page = browser_page
    expect(page.locator("#play")).to_be_enabled()
    page.locator("#handler").select_option("1")
    expect(page.locator("#evidence")).to_have_text("Manually corrected")
    page.locator("#player").select_option("1")
    page.locator("#team").select_option("1")
    expect(page.locator("#labels-layer [data-id='1']")).to_have_class("pip def active has")
    page.locator("#other").select_option("4")
    page.locator("#swap").click()
    expect(page.locator("#handler")).to_have_value("4")
    expect(page.locator("#team")).to_have_value("1")
    page.locator("#undo").click()
    expect(page.locator("#handler")).to_have_value("1")
    page.locator("#calibrate").click()
    for x,y in [(.15,.2),(.85,.2),(.85,.82),(.15,.82)]:
        for name in ["#photo canvas","#floor svg"]:
            box = page.locator(name).bounding_box()
            page.mouse.click(box["x"]+x*box["width"],box["y"]+y*box["height"])
    page.locator("#apply").click()
    expect(page.locator("#calibration")).not_to_be_visible()
    page.locator("#export").click()
    with page.expect_download() as download:
        page.locator("#json-export").click()
    data = json.loads(download.value.path().read_text())
    assert data["frames"][0]["mapping"] == "manual"
    assert data["frames"][0]["handler"] == 1
    page.locator("#export").click()
    with page.expect_download() as download:
        page.locator("#svg-export").click()
    assert 'id="markers"' in download.value.path().read_text(encoding="utf-8")


def test_upload_in_chrome(browser_page):
    page = browser_page
    expect(page.locator("#play")).to_be_enabled()
    page.locator("#handler").select_option("1")
    expect(page.locator("#evidence")).to_have_text("Manually corrected")
    page.locator("#file").set_input_files(Path("data/test.mp4").resolve())
    expect(page.locator("#context")).to_have_text("Uploaded clip", timeout=120000)
    expect(page.locator("#play")).to_be_enabled()
    expect(page.locator("#markers [data-id]")).to_have_count(10)
    shot = page.locator("#events .jump").filter(has=page.locator(".tag.shot"))
    expect(shot).to_contain_text("Missed · #6")
    expect(page.locator("#evidence")).not_to_have_text("Manually corrected")
    page.locator("#next").click()
    expect(page.locator("#frame-time")).to_have_text("0.125 s")
    page.locator("#prev").click()
    expect(page.locator("#frame-time")).to_have_text("0.000 s")
    shot.click()
    expect(page.locator("#frame-time")).to_have_text("15.875 s")
    expect(page.locator("#current")).to_have_text("Shot")


def test_unmapped_clip_has_no_invented_positions(browser_page):
    page = browser_page
    frame = dict(t=0, shot=0, players=[], matrix=None, mapping="unknown", motion=None)
    page.route("**/api/sample/tracks.json", lambda route: route.fulfill(json={"frames":[frame], "events":[]}))
    page.reload()
    expect(page.locator("#missing")).to_be_visible()
    expect(page.locator("#markers [data-id]")).to_have_count(0)
    expect(page.locator("#handler")).to_be_disabled()
    expect(page.locator("#events")).to_contain_text("No suggested actions")


def test_automatic_offense_changes_within_one_shot(browser_page):
    page = browser_page
    frames = [dict(t=i/8, shot=0, players=[dict(id=1, team=0, xy=[24,20])],
                   matrix=None, mapping="unknown", offense=i) for i in range(2)]
    page.route("**/api/sample/tracks.json", lambda route: route.fulfill(json={"frames":frames, "events":[]}))
    page.reload()
    expect(page.locator("#offense option").first).to_have_text("Auto · Light")
    expect(page.locator("#markers [data-id='1'] circle[fill='#145fcb']")).to_have_count(1)
    page.locator("#next").click()
    expect(page.locator("#offense option").first).to_have_text("Auto · Dark")
    expect(page.locator("#markers [data-id='1'] path[stroke='#bc302e']")).to_have_count(1)


def test_screen_faces_defender_and_can_be_corrected(browser_page):
    page = browser_page
    frames = [dict(t=i/8, shot=0, offense=0, matrix=[1], players=[
        dict(id=1, team=0, xy=[30, 20]), dict(id=2, team=0, xy=[32, 24]),
        dict(id=3, team=1, xy=[34 if i == 1 else 26, 20])]) for i in range(4)]
    events = [dict(kind="screen", start=.125, end=.25, actors=[1, 2], source="suggested")]
    page.route("**/api/sample/tracks.json", lambda route: route.fulfill(json={"frames":frames, "events":events}))
    page.reload()
    expect(page.locator("#play")).to_be_enabled()
    screen = page.locator("#markers [data-id='1'] .screen-mark")
    expect(screen).to_have_count(0)
    page.locator("#events .jump").click()
    expect(screen).to_have_attribute("transform", "rotate(0)")
    expect(page.locator("#markers .screen-mark")).to_have_count(1)
    expect(page.locator("#markers [data-id='1'] text")).to_have_text("1")
    page.locator("#next").click()
    expect(screen).to_have_attribute("transform", "rotate(0)")
    page.locator("#next").click()
    expect(screen).to_have_count(0)
    page.locator("#events .edit").click()
    page.get_by_label("Screen faces").select_option("270")
    page.locator("#save-event").click()
    page.reload()
    page.locator("#events .jump").click()
    expect(screen).to_have_attribute("transform", "rotate(270)")
    page.locator("#export").click()
    with page.expect_download() as download:
        page.locator("#svg-export").click()
    assert 'class="screen-mark" transform="rotate(270)"' in download.value.path().read_text(encoding="utf-8")
    page.locator("#events .edit").click()
    page.locator("#remove").click()
    expect(screen).to_have_count(0)


def test_screen_unknown_direction_and_camera_cut(browser_page):
    page = browser_page
    frames = [dict(t=i/8, shot=i, offense=0, matrix=[1], players=[
        dict(id=1, team=1, xy=[30, 20]), dict(id=2, team=0, xy=[32, 20], estimated=True)])
        for i in range(2)]
    events = [dict(kind="screen", start=0, end=.5, actors=[1], source="manual")]
    page.route("**/api/sample/tracks.json", lambda route: route.fulfill(json={"frames":frames, "events":events}))
    page.reload()
    expect(page.locator("#current")).to_contain_text("Direction unknown")
    expect(page.locator("#markers .screen-mark")).to_have_count(0)
    page.locator("#events .edit").click()
    page.get_by_label("Screen faces").select_option("0")
    page.locator("#save-event").click()
    expect(page.locator("#markers [data-id='1'] .screen-mark")).to_have_attribute("transform", "rotate(0)")
    page.locator("#next").click()
    expect(page.locator("#markers .screen-mark")).to_have_count(0)
    expect(page.locator("#markers [data-id='1'] path[stroke='#bc302e']")).to_have_count(1)


def seek_film(page, seconds):
    page.locator("#seek").evaluate("(s,t)=>{s.value=t;s.dispatchEvent(new Event('input'))}", seconds)


def test_shot_pulse_follows_release_result_and_rewind(browser_page):
    page = browser_page
    expect(page.locator("#play")).to_be_enabled()
    pulse = page.locator("#markers [data-id='6'] .shot-pulse")
    seek_film(page,15.75)
    expect(pulse).to_have_count(0)
    page.locator(".jump").filter(has=page.locator(".tag.shot")).click()
    expect(pulse).to_have_attribute("stroke","white")
    radius = pulse.locator("circle").last
    assert 0 < float(radius.get_attribute("r")) < 1.72
    seek_film(page,16.5)
    grown = float(radius.get_attribute("r"))
    assert grown > 1.72
    expect(page.locator(".shot-pulse")).to_have_count(1)
    seek_film(page,17.5)
    expect(pulse).to_have_attribute("stroke","#dc2626")
    seek_film(page,18)
    assert 0 < float(pulse.get_attribute("opacity")) < 1
    expect(page.locator("#current")).to_contain_text("Missed")
    seek_film(page,18.25)
    expect(pulse).to_have_count(0)
    seek_film(page,16.5)
    expect(pulse).to_have_attribute("stroke","white")
    assert float(radius.get_attribute("r")) == pytest.approx(grown)
    seek_film(page,17.5)
    edit = page.locator(".event").filter(has=page.locator(".tag.shot")).locator(".edit")
    for outcome,color in (("made","#008747"),("unknown","white")):
        edit.click()
        page.get_by_label("Outcome").select_option(outcome)
        page.locator("#save-event").click()
        expect(pulse).to_have_attribute("stroke",color)


def test_manual_shot_pulse_uses_end_and_stops_at_cut(browser_page):
    page = browser_page
    frames = [dict(t=i/8,shot=int(i>=6),offense=0,players=[dict(id=1,team=0,xy=[20+i,20])])
              for i in range(12)]
    events = [dict(kind="shot",start=0,end=.5,actors=[1],outcome="made",source="manual"),
              dict(kind="shot",start=.75,end=1,actors=[],outcome="missed",source="manual")]
    page.route("**/api/sample/tracks.json",lambda route: route.fulfill(json={"frames":frames,"events":events}))
    page.reload()
    expect(page.locator("#play")).to_be_enabled()
    pulse = page.locator(".shot-pulse")
    seek_film(page,.25)
    expect(pulse).to_have_attribute("stroke","white")
    expect(page.locator("#current")).to_have_text("Shot")
    seek_film(page,.5)
    expect(pulse).to_have_attribute("stroke","#008747")
    expect(page.locator("#current")).to_contain_text("Made")
    seek_film(page,.75)
    expect(pulse).to_have_count(0)
    page.emulate_media(reduced_motion="reduce")
    seek_film(page,.125)
    radius = pulse.locator("circle").last.get_attribute("r")
    seek_film(page,.625)
    expect(pulse.locator("circle").last).to_have_attribute("r",radius)
    expect(pulse).to_have_attribute("stroke","#008747")


def test_split_court_and_laser_each_fill_the_entire_panel(browser_page):
    page = browser_page
    page.set_viewport_size({"width":1476,"height":920})
    expect(page.locator("#play")).to_be_enabled()
    panel = page.locator(".stage.court").bounding_box()
    assert panel["height"] == pytest.approx(page.locator(".stage.film").bounding_box()["height"],abs=1)
    for layer in ("#board","#laser-layer"):
        assert page.locator(layer).bounding_box() == pytest.approx(panel,abs=.1)
    assert page.locator("#expand path").evaluate("p=>p.getTotalLength()") > 0
    expect(page.locator(".pass-key")).to_be_visible()


def test_court_fills_window_and_laser_stays_aligned(browser_page):
    page = browser_page
    expect(page.locator("#play")).to_be_enabled()
    board = page.locator("#board")
    page.set_viewport_size({"width":2560,"height":1440})
    assert board.bounding_box()["width"] > 1200
    page.set_viewport_size({"width":640,"height":360})
    assert board.bounding_box()["width"] > 600
    seek_film(page,14.5)
    page.get_by_role("button",name="Expand court").click()
    expect(page.locator(".film")).to_be_hidden()
    expect(page.locator("#paths .pass-path")).to_have_count(1)
    for width,height in [(1920,1080),(1366,768),(768,1024),(640,360),(390,844),(320,710)]:
        page.set_viewport_size({"width":width,"height":height})
        box = board.bounding_box()
        stage = page.locator(".stage.court").bounding_box()
        assert box == pytest.approx(page.locator("#laser-layer").bounding_box(),abs=.1)
        assert box["width"] <= width+.1 and box["height"] <= height+.1
        assert max(box["width"]/stage["width"],box["height"]/stage["height"]) > .99
        if width>height:
            assert box["width"]/box["height"] == pytest.approx(100/56,abs=.01)
        else:
            assert box["height"]/box["width"] == pytest.approx(100/56,abs=.01)
        for selector in ("#expand","#laser","#play","#seek"):
            expect(page.locator(selector)).to_be_in_viewport(ratio=.99)
    page.locator("#laser").click()
    x,y = int(box["x"]+box["width"]*.35),int(box["y"]+box["height"]*.28)
    page.mouse.move(x,y)
    page.mouse.down()
    tip = page.locator("#laser-layer path").first.evaluate("""p=>{
        const point=p.getPointAtLength(0).matrixTransform(document.querySelector('#board').getScreenCTM())
        return [point.x,point.y]
    }""")
    assert tip == pytest.approx([x,y],abs=1)
    page.mouse.up()
    page.keyboard.press("Escape")
    expect(page.locator("#expand")).to_have_attribute("aria-expanded","true")
    page.keyboard.press("Escape")
    expect(page.locator(".film")).to_be_visible()
    assert page.locator("video").evaluate("v=>v.currentTime") == pytest.approx(14.5)
    page.keyboard.press("f")
    page.get_by_role("button",name="Restore split view").click()
    expect(page.locator(".film")).to_be_visible()


def test_laser_draws_during_playback_then_fades_without_saving(browser_page):
    page = browser_page
    expect(page.locator("#play")).to_be_enabled()
    button = page.get_by_role("button", name="Laser pencil")
    expect(button).to_have_attribute("aria-pressed","false")
    page.locator("#play").click()
    button.click()
    expect(button).to_have_attribute("aria-pressed","true")
    layer = page.locator("#laser-layer")
    rect = layer.bounding_box()
    x,y = rect["x"]+60,rect["y"]+50
    page.mouse.move(x,y)
    page.mouse.down()
    page.mouse.move(x+100,y+80,steps=8)
    assert layer.locator("path").first.evaluate("p=>p.getTotalLength()") > 10
    assert not page.locator("video").evaluate("v=>v.paused")
    expect(page.locator("#board #laser-layer")).to_have_count(0)
    page.mouse.up()
    expect(layer.locator("g")).to_have_count(1)
    expect(layer.locator("g")).to_have_count(0,timeout=3000)
    page.locator("#play").click()
    page.mouse.click(x,y)
    expect(layer.locator("g")).to_have_count(1)
    page.locator("#export").click()
    with page.expect_download() as download:
        page.locator("#svg-export").click()
    assert 'laser' not in download.value.path().read_text(encoding="utf-8")
    expect(page.locator("#undo")).to_be_disabled()
    assert page.evaluate("localStorage.length") == 0
    page.keyboard.press("Escape")
    expect(button).to_have_attribute("aria-pressed","false")
    expect(layer.locator("g")).to_have_count(0)
    page.locator("#markers [data-id='1']").click()
    expect(page.locator("#player")).to_have_value("1")


def test_laser_resumes_fading_drawing_and_clears_after_last_release(browser_page):
    page = browser_page
    expect(page.locator("#play")).to_be_enabled()
    page.locator("#laser").click()
    layer = page.locator("#laser-layer")
    strokes = layer.locator("g")
    box = layer.bounding_box()
    x,y = box["x"]+50,box["y"]+60
    page.mouse.click(x,y)
    page.mouse.click(x+30,y)
    expect(strokes).to_have_count(2)
    # Start the third stroke midway through the fade, even on a slow test machine.
    layer.evaluate("""layer => {
      for (const fade of layer.getAnimations({subtree:true})) {
        fade.pause()
        fade.currentTime = 975
      }
    }""")
    brightness = "() => +getComputedStyle(document.querySelector('#laser-layer')).opacity * +getComputedStyle(document.querySelector('#laser-layer g')).opacity"
    assert page.evaluate(brightness) == pytest.approx(.5,abs=.02)
    page.mouse.move(x+60,y)
    page.mouse.down()
    expect(strokes).to_have_count(3)
    assert page.evaluate(brightness) == 1
    assert layer.evaluate("el=>el.getAnimations({subtree:true}).length") == 0
    page.mouse.move(x+80,y+50,steps=4)
    page.mouse.up()
    expect(strokes).to_have_count(3)
    assert layer.evaluate("el=>el.getAnimations({subtree:true}).length") == 1
    expect(strokes).to_have_count(0,timeout=3000)
    page.mouse.click(x,y+70)
    expect(strokes).to_have_count(1)
    assert page.evaluate(brightness) == 1


def test_laser_touch_pen_seek_and_toggle(browser_page):
    page = browser_page
    page.set_viewport_size({"width":375,"height":860})
    expect(page.locator("#play")).to_be_enabled()
    page.keyboard.press("l")
    layer = page.locator("#laser-layer")
    expect(layer).to_have_css("touch-action","none")
    layer.scroll_into_view_if_needed()
    box = layer.bounding_box()
    client = page.context.new_cdp_session(page)
    def touch(kind, points):
        client.send("Input.dispatchTouchEvent",dict(type=kind,touchPoints=points))
    touch("touchStart",[dict(x=box["x"]+40,y=box["y"]+30)])
    touch("touchMove",[dict(x=box["x"]+100,y=box["y"]+80)])
    touch("touchEnd",[])
    assert layer.locator("path").first.evaluate("p=>p.getTotalLength()") > 10
    seek_film(page,2)
    expect(layer.locator("g")).to_have_count(0)
    for kind,dx in [("mousePressed",45),("mouseMoved",120),("mouseReleased",120)]:
        client.send("Input.dispatchMouseEvent",dict(type=kind,pointerType="pen",
            x=box["x"]+dx,y=box["y"]+55,button="left",buttons=0 if kind=="mouseReleased" else 1))
    assert layer.locator("path").first.evaluate("p=>p.getTotalLength()") > 10
    page.locator("#laser").click()
    expect(layer.locator("g")).to_have_count(0)
    expect(layer).to_have_css("pointer-events","none")


def test_pass_trace_ends_at_catch_and_supports_scrubbing(browser_page):
    page = browser_page
    expect(page.locator("#play")).to_be_enabled()
    trace = page.locator("#paths .pass-path")
    seek_film(page,9.25)
    expect(trace).to_have_count(0)
    seek_film(page,9.375)
    expect(trace).to_have_count(1)
    endpoints = trace.locator("polyline").last.get_attribute("points")
    seek_film(page,9.75)
    expect(trace.locator("polyline").last).to_have_attribute("points",endpoints)
    seek_film(page,9.875)
    expect(trace).to_have_count(0)
    seek_film(page,13.875)
    page.locator("#speed").select_option(index=1)
    page.locator("#play").click()
    expect(trace).to_have_count(1)
    expect(trace).to_have_count(0)
    page.locator("#play").click()
    assert page.locator("video").evaluate("v=>v.currentTime") >= 15
    seek_film(page,1.2)
    expect(trace).to_have_count(1)
    page.locator("#trails").uncheck()
    expect(page.locator("#paths > *")).to_have_count(0)
    page.locator("#trails").check()
    expect(trace).to_have_count(1)
    page.locator("#export").click()
    with page.expect_download() as download:
        page.locator("#svg-export").click()
    svg = download.value.path().read_text(encoding="utf-8")
    assert 'class="pass-path"' in svg and 'stroke-dasharray' in svg
    assert 'movement-path' not in svg


def test_pass_only_no_trails_during_screens_or_runs(browser_page):
    page = browser_page
    expect(page.locator("#play")).to_be_enabled()
    expect(page.get_by_role("checkbox", name="Pass line")).to_be_checked()
    seek_film(page,9.625)
    expect(page.locator("#paths > *")).to_have_count(1)
    expect(page.locator("#paths .pass-path")).to_have_count(1)
    seek_film(page,11)
    expect(page.locator("#markers .screen-mark")).to_have_count(1)
    expect(page.locator("#paths > *")).to_have_count(0)
    seek_film(page,11.125)
    expect(page.locator("#paths > *")).to_have_count(0)


def test_pass_line_respects_camera_cuts_and_manual_times(browser_page):
    page = browser_page
    frames = [dict(t=i/8,shot=int(i>=7),offense=0,matrix=[1],handler=2,players=[
        dict(id=1,team=0,xy=[10+i,20]),
        dict(id=2,team=0,xy=[40,10+i]),
        dict(id=3,team=0,xy=None if i==3 else [20+i*2,25]),
        dict(id=4,team=0,xy=[15+i if i<3 else 50+i,30])]) for i in range(12)]
    events = [dict(kind="pass",start=.0625,end=.5625,actors=[1,2],source="manual"),
              dict(kind="pass",start=.75,end=1.25,actors=[1,2],source="manual")]
    page.route("**/api/sample/tracks.json",lambda route: route.fulfill(json={"frames":frames,"events":events}))
    page.reload()
    expect(page.locator("#play")).to_be_enabled()
    seek_film(page,.25)
    line = page.locator("#paths .pass-path polyline").last
    expect(line).to_have_attribute("points","10.5,20 40,14.5")
    expect(page.locator("#paths > *")).to_have_count(1)
    seek_film(page,.625)
    expect(line).to_have_count(0)
    seek_film(page,.75)
    expect(page.locator("#paths > *")).to_have_count(0)


def test_last_seen_is_display_only_and_expires(browser_page):
    page = browser_page
    frames = [dict(t=i/8, shot=int(i>=33), offense=0, matrix=[1],
                   players=[dict(id=1, team=0, xy=[24,20])] if i<4 or 29<=i<33 else [])
              for i in range(35)]
    page.route("**/api/sample/tracks.json", lambda route: route.fulfill(json={"frames":frames, "events":[]}))
    page.reload()
    expect(page.locator("#play")).to_be_enabled()
    def seek(t):
        page.locator("#seek").evaluate("(s,t)=>{s.value=t;s.dispatchEvent(new Event('input'))}",t)
    stale = page.locator("#board .last-seen")
    seek(1)
    expect(stale).to_have_count(1)
    expect(stale).to_have_attribute("transform", "translate(24 20)")
    expect(page.locator("#player")).to_be_disabled()
    expect(page.locator("#players-count")).to_contain_text("0 detected")
    page.locator("#last-seen").uncheck()
    expect(stale).to_have_count(0)
    page.locator("#last-seen").check()
    expect(stale).to_have_count(1)
    seek(3.5)
    expect(stale).to_have_count(0)
    seek(4.125)
    expect(stale).to_have_count(0)
    seek(1)
    expect(stale).to_have_count(1)
    page.locator("#export").click()
    with page.expect_download() as download:
        page.locator("#json-export").click()
    assert json.loads(download.value.path().read_text())["frames"][8]["players"] == []


def test_missing_player_prediction_and_last_observation_are_distinct(browser_page):
    page = browser_page
    frames = [dict(t=i/8, shot=0, offense=0, matrix=[1],
                   players=[dict(id=1, team=0, xy=[20+i,20])] if i<4 else []) for i in range(6)]
    frames[4]['projections'] = [dict(id=1,team=0,xy=[24,20],kind='forecast')]
    page.route("**/api/sample/tracks.json", lambda route: route.fulfill(json={"frames":frames, "events":[]}))
    page.reload()
    expect(page.locator("#play")).to_be_enabled()
    page.locator("#seek").evaluate("s=>{s.value=.5;s.dispatchEvent(new Event('input'))}")
    expect(page.locator("#board .prediction")).to_have_attribute("transform","translate(24 20)")
    expect(page.locator("#board .prediction path[stroke-dasharray]")).to_have_count(0)
    expect(page.locator("#players-count")).to_contain_text("1 predicted")
    expect(page.locator("#player")).to_be_disabled()
    page.locator("#gap-mode").select_option("last")
    expect(page.locator("#board .prediction")).to_have_count(0)
    expect(page.locator("#board .last-seen")).to_have_attribute("transform","translate(23 20)")
