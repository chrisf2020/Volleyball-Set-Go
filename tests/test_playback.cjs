// Run with node tests/test_playback.cjs. Exercise the dashboard with simulated media clocks.
const assert = require("node:assert/strict");
const html = require("node:fs").readFileSync(__dirname + "/../volleyball_set_go/dashboard.html", "utf8");
const nodes = {};
const document = {
  querySelector(id) {
    return nodes[id] ??= {
      currentTime: 0, paused: true, hidden: true, listeners: {},
      addEventListener(name, fn) { this.listeners[name] = fn; },
      hasAttribute(name) { return name in this; },
      pause() { this.paused = true; }, async play() { this.paused = false; }, load() {}
    };
  }
};
const requestAnimationFrame = () => {};
const state = {
  frames: 300, fps: 30, has_recording: true, status: "running",
  teams: [], score: {}, event_count: 2,
  events: [1, 5].map((time, i) => ({time, automatic: {sets: i+1}}))
};
const fetchCalls = [];
const fetch = async (url, options = {}) => {
  fetchCalls.push({url, options});
  if (url.startsWith("/api/preview/")) {
    return {ok:true,json:async () => ({frames:[[[null,1,2,11,22]]]})};
  }
  if (url.startsWith("/api/ball/")) {
    return {ok:true,json:async () => ({frames:[null]})};
  }
  return {json: async () => state};
};
const script = html.split("<script>")[1].split("</script>")[0];
eval(script.replace("    pollState();", "") + `
(async () => {
  let count;
  renderRallies = list => count = list.length;
  renderTeams = () => {};
  await updateState();
  assert.equal(recording.paused, false);
  recording.playbackRate = 2;
  recording.currentTime = 5;
  recording.listeners.ratechange();
  assert.equal(count, 2);
  recording.currentTime = 1;
  recording.listeners.seeking();
  assert.equal(count, 1);
  state.output_ready = true;
  await updateState();
  assert.equal(count, 1);
  assert.equal(nodes["#auto-sets"].textContent, 1);
  recording.currentTime = 12;
  recording.listeners.timeupdate();
  assert.match(nodes["#view-label"].textContent, /0:10/);
  state.source_frames = 600;
  state.frame_stride = 2;
  recording.currentTime = 21;
  recording.listeners.timeupdate();
  assert.match(nodes["#view-label"].textContent, /0:20/);
  state.score_source = "floor";
  await updateState();
  assert.equal(nodes["#score-source"].textContent, "FLOOR ESTIMATE");
  const corrected = {...state, timeline_revision: 1, score_source: "ocr",
    events: [{time: 1, automatic: {sets: 0}}, {time: 5, automatic: {sets: 1}}]};
  Object.assign(state, corrected);
  latestState = {...state, timeline_revision: 0};
  await updateState();
  assert.equal(nodes["#score-source"].textContent, "SCOREBOARD OCR");
  assert.equal(nodes["#auto-sets"].textContent, 1);
  delete state.source_frames;
  const marks = [];
  const overlayCalls = [];
  recording.videoWidth = 640;
  recording.videoHeight = 360;
  canvas.getContext = () => ({
    fillStyle: "",
    strokeStyle: "",
    globalAlpha: 1,
    clearRect() { marks.length = 0; },
    beginPath() {},
    fill() { overlayCalls.push({type:"fill", fillStyle:this.fillStyle}); },
    stroke() {
      overlayCalls.push({
        type:"stroke", strokeStyle:this.strokeStyle, globalAlpha:this.globalAlpha
      });
    },
    ellipse(cx, cy, rx, ry) {
      overlayCalls.push({type:"ellipse", fillStyle:this.fillStyle});
      marks.push(["ellipse", Math.round(cx), Math.round(cy)]);
    },
    strokeRect(...args) { marks.push(args); },
    strokeText() {}, fillText(id) { marks.push(id); }
  });
  boxes = [[[7, 10, 20, 60, 90]], []];
  latestState.frames = 2;
  drawHighlights(0);
  assert.ok(marks.some(m => Array.isArray(m) && m[0] === "ellipse" && m[1] === 35));
  assert.ok(marks.includes("#7"));
  assert.equal(overlayCalls.some(call =>
    call.type === "fill" && call.fillStyle === "rgba(12, 14, 18, 0.28)"
  ), false);
  assert.equal(overlayCalls.some(call =>
    call.type === "stroke" && call.globalAlpha === 0.38
  ), false);
  assert.ok(overlayCalls.some(call =>
    call.type === "stroke" && call.globalAlpha === 0.96
  ));
  drawHighlights(1/30);
  assert.deepEqual(marks, []);
  drawHighlights(0);
  assert.ok(marks.includes("#7"));
  drawHighlights(12);
  assert.deepEqual(marks, []);
  await new Promise(resolve => setImmediate(resolve));
  assert.ok(marks.some(m => Array.isArray(m) && m[0] === "ellipse" && m[1] === 6));
  recording.paused = false;
  recording.currentTime = 35;
  drawHighlights(35);
  assert.equal(recording.paused, false);
  recording.currentTime = 70;
  recording.listeners.seeked();
  assert.equal(recording.paused, true);
  await new Promise(resolve => setImmediate(resolve));
  assert.equal(recording.paused, false);
  assert.equal(previewFrames.has(70 * 30), true);
  assert.ok(marks.some(m => Array.isArray(m) && m[0] === "ellipse" && m[1] === 6));
  showRecording(false);
  assert.equal(count, 0);
  stepFrame(1);
  assert.equal(videoPlayer.currentTime, 2/30);
  showRecording(true);
  assert.equal(count, 2);
  await fetchPreview(0);
  await loadBall(0);
  for (const url of ["/api/preview/0", "/api/ball/0"]) {
    const request = fetchCalls.find(call => call.url === url);
    assert.deepEqual(request.options.headers, {"X-Dashboard-Request": "1"});
  }
  recording.duration = 100;
  const circles = [];
  ballLayer.getContext = () => ({
    clearRect() { circles.length = 0; }, beginPath() {}, stroke() {},
    arc(x,y) { circles.push([x,y]); }
  });
  trackedBalls = [[123, 76], null];
  ballFrames.set(0, [900, 10]);
  drawBall(0);
  assert.deepEqual(circles, [[123, 76]]);
  drawBall(1/30);
  assert.deepEqual(circles, []);
})();
`);
