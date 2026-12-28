# MatteDesk – changelog

## 0.74 – 2026-12-28
- **Roto (beta): curve tools on the left toolbar.** Points (S), tangents (T: drag out two equal ones, click = sharp corner,
  drag one end = break it), add point (G) and remove point (R), both in every frame. The hand now only moves the view.
- **Many frames at once (F).** Moving a point changes it in the whole shot or in a chosen range of frames (from this frame,
  up to it, between keys, or typed in), without a key. Outside the range the correction fades. A shape can have several
  ranges, listed in the palette.
- **Scale and rotate the selected points** with a frame around them: corner = scale, side = one direction, circle = rotate.
  Shift = without proportions / 15 degree steps, Ctrl = about the centre, Ctrl+A = the whole shape.
- "Turn again" makes the points anew: added and removed points are lost, corrections are carried over.
- Fixes: with a backlit plate loaded, the tabs under Fixes could move away from their button; a narrow window cut the last
  stage tab.

## 0.73 – 2026-12-27
- **Roto (beta)** – a new optional stage in Fixes. A finished matte becomes a few Bézier shapes with the same points through
  the whole shot; you correct them in key frames and the matte follows the dragged point live in Alpha / Comp. Every shape
  is a layer with its own keys, softness per point, copy / paste of keys, box selection and "Split" between two points.
  People can be split into body parts and fingers (Sapiens2-pose-0.4B, installed from Doctor).
  Export: Nuke Roto node with keys only where you set them, After Effects `.jsx`, Resolve / Fusion `.setting`.
  *Beta: new and little tested on real shots; the After Effects and Resolve exports have not been opened in those programs
  yet. Please report what breaks with "Report a problem".*
- **Stop motion: held frames.** Repeated pictures are found by themselves and shown as groups on the timeline (kind of
  footage: auto / ordinary film / stop motion). SAM 3.1, MatAnyone2, VideoMaMa, ViTMatte / BiRefNet_HR-matting and Inpaint
  compute each picture once and give the whole group one result: no jitter on a held pose and less waiting. Keys and
  corrections act on the whole group.
- **Simpler Inpaint (Cleanup, beta).** The program picks the way itself: a clear plate when there is one, otherwise
  anchors (Qwen-Image-2.1) and MiniMax-H3. Replace has "Preview the look" before the long run. Band points and the patch
  inset are on the left toolbar.
- **Core fixes:** every layer keeps its own strokes and keys (a Remove stroke could make a new layer disappear), and a
  Remove stroke on an object in front is tracked on what you painted.
- **Deflicker** on strongly flickering plates leaves about half of the flicker it left before.
- Fixes: the first stroke or point no longer resets the zoom; the zoomed-in mask refreshes after Update frame.

## 0.72 – 2026-12-22
- **Repair is its own mode** next to Cut-out and Cleanup: pick a plate on the bar, then frame check → denoise / deflicker →
  alignment to the beauty in one palette, the next step lit. "Repair" in the project dialog is off by default.
- **New project starts faster.** The first frame opens at once with the "New object" palette; the other proxies are
  computed in the background and lock nothing.
- **Exposure and gamma for the models.** Sliders by the plate selector: moving them changes the view only, Apply gives the
  same picture to SAM 3.1 and the edge engines – for edges lost in bright areas. Earlier masks are marked for recompute.
- **Core from / Edge from: beauty or backlit**, per object (with a backlit plate loaded).
- **Invert mask** in Select: SAM 3.1 picks the background, the object is the rest of the frame.
- **Correct with clear plate** – one switch (Advanced) for MatAnyone2, VideoMaMa, ViTMatte and LTX-2.5; the result is a
  version of its own.
- **SAM 3.1 points:** every + point ends up in the mask (a missed one is retried on a tight crop), points work in frames
  with ⊕ / ⊖ corrections, Ctrl+Z removes one point at a time.
- **Export = preview (changed):** every matte is written whole, exactly as shown; objects in front are no longer
  subtracted from the ones behind. Layer order is set in the comp.
- **Cleanup (beta)** laid out like Cut-out: one Inpaint palette, Advanced folded away, the run buttons always in view.
  With a clear plate the patch comes from it and the model fills only its holes; only the object's own frames are computed.
- **Clear plate alignment** measures the real shift (some shifted plates were reported as aligned); saving aligned frames
  and plate denoise are several times faster.
- **VideoMaMa:** resolution, batch and overlap on auto, following the free GPU memory.
- **MergeMatte node:** a "match edge to BG" button that works inside Nuke.
- **GPU and ComfyUI:** other programs using the card are listed; a busy ComfyUI is no longer reported as closed; Start
  ComfyUI button next to the offline indicator.
- A project folder copied from another computer opens.
- Fixes: ⊕ / ⊖ correction in a frame without a key ended with an error; the Cleanup panel took about 12 s to open with
  ComfyUI off; Doctor showed ViTMatte as not installed while the stage worked.

## 0.71 – 2026-12-08
- **One plates window.** The gear by the plate selector, "Manage plates" in the Plates view and Project ▾ › Plates… open
  the same window as the new-project wizard: plate repair under every plate, a status line (frames, proxy, preview,
  remove) and the target background BG field. Clearing an auxiliary plate's field and saving removes it from the project
  (files on disk stay).
- **One file picker** for plates and external masks: click any frame of a sequence or an MP4 / MOV – the sequence is
  found by itself.
- **Replacing the beauty with another clip.** A warning first, with every object, its keyframes and its size; then the
  objects (keys, masks, results) and the old beauty's proxies / frame check are deleted, exports stay, and the timeline
  takes the new clip's range and resolution. The shot manifest is never written. A beauty replaced in an older version
  (timeline still the old clip's) is detected the same way.
- **New project:** plate frame check (QA) off by default.
- **New object:** the Core layer switches to 35 % and, when a prompt is given, Update frame runs by itself; the Edge
  layer switches to 35 % when a stage gets a frame preview or a whole result. The stage preview overlay follows the Edge
  layer slider.
- Fix: the Core layer slider could stay locked at 0, so the SAM 3.1 points of a new object were not shown.

## 0.70 – 2026-12-07
- **Simpler interface.** Project ▾ menu (New / Open / Recent / Plates… / Save / Save as…, Ctrl+O / Ctrl+S /
  Ctrl+Shift+S) and a start screen; a new project needs only the working folder and the Beauty plate. Plate repair is
  chosen under each plate and runs as one background chain (frame check → fixes → denoise / deflicker → clear-plate
  alignment). Four phases instead of ten stages: 1 Select · 2 Edge · 3 Fixes · 4 Export, with stage tabs. Long
  descriptions behind a small (i). "Save as…" copies the project to another folder.
- **Doctor reorganised.** Categories like the app's phases (System and ComfyUI · Plates · Select · Edge · Cleanup); in
  each, one block per engine with ONE "Install all" – an engine's parts (nodes, weights, patches) are never installed
  apart, because it works only with all of them. Expand a block to see what it consists of; the download size is on
  the button. The ComfyUI / MatteDesk / weights settings are clear label | field cards.
- **A stage without its model tells you what to download.** Clicking a locked stage opens "Download all" with the
  engine's parts, their licences, the VRAM warning for your card and the total size.
- **MergeMatte "auto from background".** Decontaminate / darken / match edge are chosen for the Comp background (the
  lowest "background in edge") and chosen again on every background change – about 2–4 s on a 6K frame, with a
  progress bar.
- **Final Touch brush opacity** (per stroke; exported to Nuke exactly – a mask RotoPaint + Merge, checked in Nuke 15.0).
  The brush has its own palette; "Clear brush" sits right under the brushes in every stage (SAM 3.1: the hand-drawn
  strokes go, the SAM 3.1 selection stays).
- **Simpler edge palettes** (MatAnyone2, VideoMaMa, ViTMatte / BiRefNet, LTX-2.5): Preview frames / Run as one lit pair
  (preview first, then the whole run), the band description behind (i), band mode / points / model settings under a
  collapsed Advanced, softer feather sliders; ViTMatte / BiRefNet without the zone list.
- **Groups:** the ViTMatte band runs around the whole group by default; the group's mask in the Objects palette is its
  output – the export and Cleanup take it.
- **Stages:** a computed core stays usable after every key is deleted; an outdated core no longer locks the later
  stages (a warning instead).

## 0.66 – 2026-12-03
- **One local ComfyUI.** When ComfyUI is already running or starting on another port, MatteDesk uses it instead of
  starting a second server of the same install. MatteDesk closes or restarts only the ComfyUI server it started itself,
  and only after a confirmation; Comfy Desktop's server is never touched.

## 0.65 – 2026-12-02
- **Fix: stage 3 MatAnyone2 still shown as unavailable in 0.64 although the Doctor said it was installed.** When
  ComfyUI is running, the stage now asks ComfyUI itself whether the MatAnyone2 nodes and the `matanyone2.pth` weights
  are there (the same answer the Doctor shows) – it no longer depends on which folder MatteDesk thinks ComfyUI uses.
  With ComfyUI switched off, the files on disk decide as before.

## 0.64 – 2026-12-01
- **Fix: stage 3 MatAnyone2 shown as "model unavailable" although it was installed** (0.63, when the MatAnyone2 node
  came from ComfyUI Manager as `comfy-matanyone2`). The node pack is now found by the node it registers, not only by
  its folder name; the Doctor's VRAM-patch check and "Install" use the same folder (no second copy).
- **Doctor: free space for every drive MatteDesk uses** – ComfyUI models, ComfyUI, the project and the program, each
  with its own minimum; the problem report always includes it.
- **Faster ComfyUI stages:** VideoMaMa runs at the model's size with the band in its box and segments pipelined (no RAM
  spike on large crops); MatAnyone2, SAM 3.1 crops and LTX-2.5 Alpha-Gen prepare inputs and write results while
  ComfyUI computes; ComfyUI inputs written uncompressed and cleaned up once idle.
- Band points: a tracked point = its key position + the CoTracker3 motion (the raw track could jump to another part of
  the outline); band lines and VideoMaMa / LTX-2.5 previews use the tracked points, so the preview = the result.
- Crops and stages stay within the object's life range; a group lives as long as its members, with a choice of the
  group mask.
- Keys: copy / paste on every key lane (Ctrl+C / Ctrl+V, right-click menu).
- Core: faster stabilisation; a front object covering most of the core counts as the same object, not an occluder.
- A moved project folder opens without the shot manifest. Stage 1: only negative points without a prompt give a clear
  message instead of a server error.

## 0.63 – 2026-11-23
- **New: export the edge band to Nuke or After Effects.** The "⇪ Export" of the band palettes (stages 3 / 4 / 5 / 7)
  and of the Inpaint patch band writes the band as a Nuke Roto (clipboard / .nk file: band edges + feather ends, each
  shape followed across frames with one point count) or as After Effects masks (.jsx script for the active comp).
- **New: band tracker export** in the same menu: the band points (followed by CoTracker3) and the mask centre as a Nuke
  Tracker4 or as After Effects nulls – the motion of the masked object for match-moves.
- Band export of a group covers the whole work area; frames are computed side by side (a 6K group band, 49 frames:
  ~3.5 min -> ~1 min, identical files).
- One "⇪ Export" button everywhere (Final Touch, MergeMatte, band palettes, patch band) with a clearer look.
- **Inpaint (beta):** computed versions on top of the panel as readable cards, fresh versions highlighted, a 📂 button
  shows a version in Explorer; the model's mask covers the patch band with its band points and the generation margin
  counts from the band's edge (default 4 px); anchors get a soft edge outside the generation mask (no hard patch
  outline on a soft background); previews use the viewer's colour curve (no exposure jump on the paused frame).
- **Faster patch band preview** (a 6K group with a MiniMax-H3 token: 8.6 s -> 0.1 s a frame) and band previews that
  refresh after the last slider move without showing stale lines.
- Stage 2: brush corrections computed on the object's window (Apply ~7× faster on a 6K object). Stage 1: fix for a
  stale start frame. The progress window shows a thumbnail of the last frame; downloaded results are removed from the
  ComfyUI output folder.
- Layout: the patch band row on one line, the Objects palette rows no longer overlap, the Export palette labels sit
  above their fields.

## 0.62 – 2026-11-23
- **Faster mask export.** Frames are written by several processes at once (config `export_workers`, auto = CPU cores − 4,
  at most 8) and each object's alpha is read as one channel – a 148-frame 6K shot with two objects went from ~5.7 min to
  under 1 min; the files are bit-identical to the old export.
- **Fix: stage 1 did not save the mask 1+2 after the SAM 3.1 core.** The write failed silently, so stages 3–5 and the
  export stabilised every frame of the core again (minutes on long 6K shots). It is saved again; a failure now shows a
  warning, and "Cancel" in that step no longer pretends the job finished. Objects computed with an older version build
  the mask once on first use (or after "▶▶ Recompute outdated").
- Core stabilisation cache keeps the whole-shot run – short zone previews no longer push it out.
- **Faster edge band:** band lines of stages 3 / 4 / 7 and the whole-outline zone of stage 5 (ViTMatte / BiRefNet) are
  computed on a crop around the object (same lines, ~2.7–3.3× faster on 6K); the stage 5 zone band uses the same
  request as the other stages, so it no longer waits for another running job. Zone / brush tracking (CoTracker3) reads
  the frame proxies (~100 s less loading on a 148-frame 6K shot).
- **New: external mask as the core** (stage 1, "📂 Load external mask…"): your own EXR / PNG / TIFF mask sequence
  (channel A or R) becomes the object's core, crops and keys; "↩ Back to SAM 3.1" removes it.
- **New: view the plate through the colour profile curve** (stage 0, "👁 View through profile") – view only, the models
  still compute on the fixed display image.
- Alt + pen drag pans the viewer (graphics tablets).

## 0.61 – 2026-11-17
- **Fix: Comfy Desktop 2 installed outside C: was not found.** The ComfyUI folder is now read from Desktop's own
  installations.json / installDir, so an install on another drive is detected (before, the Doctor could not install the
  MatteDesk nodes and MatAnyone2 failed with "LoadMatAnyone2Model not found").
- **Fix: the Doctor crashed on Windows 11** when a folder sits behind a junction Windows does not trust (WinError 448,
  "untrusted mount point"); such a folder now counts as missing – also when detecting ComfyUI portable / from git.
- ComfyUI not running: the error now says "ComfyUI is not responding – start ComfyUI" instead of "Comfy rejected the graph:
  urlopen error 10061"; a node missing in ComfyUI is named with what to install. Stage 3 MatAnyone2 is locked in the stage
  bar while its node packs (ComfyUI-MatAnyone2, MatAnyone2-Keyframes) are missing, not only its weights.
- **Fix: MiniMax-H3 left the removed object in fast motion.** The noise mask now goes to the model one mask per latent
  token (the union of its 4 frames); ComfyUI's resize to the latent used to sample a later frame, so an object moving fast
  stayed unmasked in the first frames of a token. The "Frame mask" preview shows the model's own mask of the frame, and the
  anchors palette warns when two anchors fall into one token (only one of them can hold).
- The same object stays selected when switching between Cut-out and Cleanup.

## 0.60 – 2026-11-16
- **New (beta): Cleanup mode – C1 Inpaint.** The "✂ Cut-out / 🧹 Cleanup" switch in the header: pick an object or group in
  the Objects palette and remove or replace it in the plate. The mask comes from MatteDesk (any version, the same band
  system as the cut-out stages: outside / feather sliders and band points); kept objects are protected by their soft alpha.
  Engines: MiniMax-H3 (video-to-video under the mask), Wan 2.2 Fun VACE (fits 12 GB; "fast" = 4 Lightning steps),
  LTX-2.5 (IC-LoRA inpainting), VOID (remove only, whole shot at once) and LaMa. Look anchors made with Qwen-Image-2.1 (main
  + linked anchors, transitions between anchors, history of generations, import / export), a local prompt assistant
  (Qwen3-VL-4B) that checks and writes the description, patch levelling (one gain per channel for the shot) and grain,
  "⟲ Recompose" without the model, SeedVR2 upscale of a version. Versions keep their model, description, anchors and seed;
  results in <work>/inpaint (RGBA patch for a Merge over in Nuke, full composite, the plate "cleaned" for A/B). Cleanup 3D
  (3D camera, cards, keys, projection) is still being built and is switched off in this release.
- **New: Final Touch to Nuke, section by section.** Every palette section has an "⇪ Export" button: Nuke clipboard
  (Ctrl+V connects to the selected node), a .nk file, After Effects later. Grade = Grade → Dilate → Blur with the current
  values, Brush = the strokes as a RotoPaint (each stroke on its own frame), MergeMatte = its node. In the export, "Final
  Touch in Nuke" turns the corrections into live nodes in the MASKI column (baked / Grade as nodes / + RotoPaint); the
  object's multi-EXR channel stays baked. Calibrated against Nuke 15 renders: Grade exact, Blur within 0.0004, the brush
  within 1 % of the alpha on average. The motion blur stays baked (no node equivalent).
- **Plates:** DPX (8 / 10 / 12 / 16-bit) read natively; stage 0 denoise on the GPU (CPU fallback, "Przerwij" works);
  the shutter angle measured on the plate for the motion blur; clear-plate alignment "transform only" (no local warp);
  cleanup renders keep 10–16-bit depth.
- **Doctor:** model weights in a folder of your choice outside ComfyUI (models already downloaded by ComfyUI nodes are
  found); update / roll back ComfyUI installed from git; installs Wan 2.2 Fun VACE (+ Lightning LoRAs), VOID natively in
  ComfyUI, Qwen-Image-2.1, the prompt assistant; ViTMatte is "ready" only with its weights.
- **Deleting is permanent everywhere** (object, version, anchor…): a red warning says what goes and how much space it frees;
  version numbers are never reused.
- UI: one number field for every slider, one collapse button for every floating palette, the timeline playhead drags with a
  tablet pen, the restart bar replaces the old server, MergeMatte says why the Comp view shows the plain cut-out.
- Fixes: the GPU manager retries a ComfyUI prompt once after running out of memory; plate proxies follow their source; the
  LTX-2.5 VRAM verdict no longer overwrites stage 7's; Final Touch GPU erode.

## 0.50 – 2026-10-30
- **New (testing): object groups.** Several objects (e.g. face, hair, dress, earrings) join one group – its own entry in the
  Objects palette. Every member computes its stages on its own and brings the result it is set to ("Into group from":
  Core / MatAnyone2 / VideoMaMa / ViTMatte–BiRefNet / LTX-2.5 / Final Touch / a version); the group's mask is the members'
  composition with seams (seam reach per member) that close the gaps between them, a member is switched on / off with its
  checkbox. A group runs stages 3 / 4 / 5 / 7 and Final Touch as a whole and exports as one layer; old "parts" are migrated
  on project open. Picking a member opens the stage of its source, going back to the group returns to the group's stage.
- **New: a first comp in Final Touch – MergeMatte, exported to Nuke as a node.** A palette with choke / soften,
  decontaminate, darken and match edge, light wrap, flare, colour bleed, edge blur, log and mix, previewed live on the GPU in
  the Comp view (~20–130 ms per 1080×1920 frame instead of ~4 s; within 1/255 of the Python port). Neutral defaults
  (= a plain linear Merge over), a hair preset, typed values (arrows ±0.1 / ±0.01, up to 4× past the slider). "⧉ Nuke"
  copies the node with the object's settings to the clipboard (+ an .nk file); the .nk export gets a MERGEMATTE backdrop per
  object. The choke preview is approximate (Nuke's FilterErode is not matched 1:1 yet).
- **Final Touch:** black / white / gamma / erode / blur live on the GPU (within 1/255 of the server); with motion blur on, the
  preview skips it until the server's frame is in. The base never jumps silently any more – an out-of-date stage result stays
  the base, marked ↻ with the reason. The base list names the stage 5 engine (BiRefNet / ViTMatte).
- **Stage 2 (CoTracker3):** fix layers – any number of Add / Remove layers, strokes go to the active one, the timeline and the
  image show its keys; the main functions in a palette on the left; the frame's mask (core + fix) shown live while painting;
  "brush strokes" eye with opacity. Deleting the last key deletes the fix; deleting / switching off every layer rebuilds the
  mask 1+2 to the core (the group and the "core (1+2)" export used to keep the deleted fixes). The fix area after scrubbing
  the timeline ~6× faster (same result).
- **Export:** the main controls in a palette on the left; Alpha / Comp show the mask of the chosen export source.
- **Comp view** blends in linear light (like Nuke's Merge over); its background follows the compare bar (BG plate / colour /
  checker). Brush strokes are drawn as one flat layer – overlaps no longer look darker.
- "Inset: whole core" band option (the band covers the whole core – e.g. hair as its own object); the brush circle follows
  the cursor with the pen-pressure radius; the Doctor shows pip's real error.

## 0.42 – 2026-10-26
- **Version comparison for stages 3–7:** one A / B / difference panel (keys A / B / D, Q = band preview), a list of versions with
  a trash button each (moved to the project trash after showing the size; a version in use cannot be deleted and says why),
  a click on a version makes it active; the picked version always reaches the viewport.
- **Alpha / Comp only with a result:** in the edge stages (3 / 4 / 5 / 7) the Alpha and Comp tabs open once the stage has its own
  result (a version, a "Preview frames" run or a picked version) – an uncomputed stage no longer shows the SAM 3.1 core as its
  cut-out; switching stages quickly no longer leaves them on from the previous stage. The view you pick rules in every stage;
  no green tint over Comp / Alpha.
- **Smooth playback in Alpha / Comp:** the preload and the background sweep load the mask that is actually drawn (the stage's
  mask), so Play no longer stutters.
- **Stages 1–2:** the Plate view shows the selected object's core in every frame like the Core view (the eye in the Objects
  palette hides it). Stage bar grouped into Core (1 + 2) and Edges (3 / 4 / 5); stage 5 panel tidied.
- **Stage 5:** one whole-outline zone per object (a second one is refused, "New zone" is disabled while one exists); "Preview
  frames" stays visible in Alpha even when the stage has an older version.
- **Band points:** an object behind another one no longer waits minutes before CoTracker3 starts (the front object's mask is
  read once per frame); the tilt of the points is kept on crops (MatAnyone2, VideoMaMa, LTX-2.5); default bands and Sapiens2
  proposals never cross the core edge.
- **GPU memory:** one release before every stage (our GPU workers + ComfyUI's models), waiting until ComfyUI has really freed
  its memory, and a warning whenever ComfyUI's GPU memory spills into system RAM.
- **Fixes:** the "Update changes" progress counts frames (one key showed "2/2"); the SAM 3.1 core is stabilised once per run
  (cached on disk); the mask 1+2 cleanup keeps holes; reading and saving an object is safe when two
  tasks touch it at once (Windows: an object could briefly look as if it had no mask).

## 0.41 – 2026-10-25
- **One edge band in every stage:** MatAnyone2 (stage 3), VideoMaMa (4), ViTMatte (5) and LTX-2.5 (7) use the same band –
  the same sliders (outer band, core inset, both feathers), the same band points and the same defaults (40 / 2 px, feathers
  8 / 8); at equal values the band is identical in every stage. Sliders and points are shared by the object with one
  "detach" for a stage that needs its own. VideoMaMa composes only through the band; LTX-2.5 "raw" stays the only mode
  without a band.
- **Band points:** tilt the whisker pair round the point, grab the whole whisker line, Shift = symmetric whiskers; the points
  hide with the band preview; tracking runs in one long-lived CoTracker3 process (weights loaded once) and an edit cancels
  the tracking of the previous point set – a 5-frame preview right after editing points went from ~6 min to ~1–2 min; the
  job bar says "Tracking band points (CoTracker3)" while it waits.
- **Whole-outline zone (stage 5):** the band is the trimap's unknown area – the model replaces the core in the whole band,
  so inward whiskers cut out background the core had taken for hair.
- **Faster, lighter edge stages:** temporal smoothing streams a sliding window with parallel optical flow (a 4K hair zone
  needed ~41 GB of RAM, now a few GB; ~1.7x faster; results bit-identical), "Abort" works during the smoothing, all
  ViTMatte tiles of a frame go to the model in one request, stage 3 is finished frame by frame.
- **Hair preset default:** ViTMatte at 1/2 resolution (504 px), fine tune 0.5, no temporal smoothing (flow_mean r3 x2 when
  switched on).
- **Final Touch:** corrections drawn on the Core overlay, no black frame between strokes, faster stroke preview; it is now the
  only motion blur (the per-stage alpha motion blur was removed).
- **Experiments:** the mask 1+2 can be the base once the core is computed.
- **UI:** "REPAIR" button (wrench) for plate cleanup, "Update changes" instead of "Recompute all", the logo badge opens About.

## 0.40 – 2026-10-24
- **Viewport overlays on the GPU:** mask tint, outlines, the Alpha view and the comp are drawn on the graphics card (the CPU path
  stays as a fallback) – smoother scrubbing and zoom on 4K shots.
- **App-styled controls:** sliders (amber fill, grey when disabled), checkboxes, radio buttons, selects, the file button and
  scrollbars match the app; native controls are dark.
- **Layers panel:** the parts of a group are indented under the main object (guide line, main object in bold).
- **Core:** a warning when an object in front has no core yet (nothing is subtracted there); trimming an object's life (no key in
  the hidden frames) keeps its core valid.
- **Edge band:** editing band points is faster; "Propose band (Sapiens2)" spaces the points with a ramp and respects inset 0.
- **"Report a problem":** the page no longer freezes on long texts.
- **Fixed: plates carried over from the previous shot.** The Open project dialog kept the backlit / clear plate paths of the
  previously opened shot when the new one had none, and they were saved into the new project. The fields now take the shot's
  values or are cleared, and opening or creating a project refuses a backlit / clear plate whose resolution differs from the beauty.
- **README:** current stage list (Final Touch, BiRefNet / ViTMatte, shared edge band, Sapiens2) and the demo video.

## 0.39 – 2026-10-23
- **Fixed: "Report a problem" → "Send" did nothing visible** before the preview / consent. Now it asks for a description
  when empty, builds the preview by itself and outlines the consent box in red; without consent the button looks dimmed.
- **Final Touch on a hard base:** with the "mask 1+2" base (0 and 1 only) the palette explains that black / white / gamma
  change only semi-transparency (here: soft brush strokes) and dims those sliders; erode, blur and motion blur act on the
  whole alpha. Pick a soft-edged base (MatAnyone2, VideoMaMa, ViTMatte / BiRefNet, LTX-2.5) to grade the whole matte.

## 0.38 – 2026-10-23
- **Fixed: "No key in the work area"** – the work area is shared by all objects (e.g. set while working on a second object),
  so "Compute all" of an object whose keys lie outside it was refused with no hint why. The dialog now lists the object's
  key frames and offers "Extend the range to F…–…" (to the nearest key), which recomputes right away. An object without
  any key gets "place SAM 3.1 points".

## 0.37 – 2026-10-23
- **Fixed: "Reload ComfyUI"** (the lost-connection banner) closes a hung ComfyUI again – in 0.36 it failed with
  "No module named 'psutil'". psutil is now bundled with the installer; a copy from git / ZIP whose environment was made
  earlier closes the process with the Windows `taskkill` instead. A process that is not ComfyUI is still never closed.

## 0.36 – 2026-10-23
- **New: "Propose band (Sapiens2)"** – Sapiens2-seg-0.4B recognises body parts in the frame and sets the band points of the
  object band: wide on hair, narrow on clothes, thin on skin (never less than the automatic width). People only; one key frame,
  CoTracker3 tracks the points, you fix them with the whiskers. Optional model (Sapiens2 License, commercial use allowed).
- **ComfyUI lost connection:** a banner in the middle of the screen with "Reload ComfyUI"; the footer shows the live ComfyUI status.
- **Band preview:** dashed lines only in stages 3 / 4 / 5 / 7, also while a slider is held.
- **Doctor – ComfyUI Desktop paths:** the ComfyUI folder, the models folder and the port of ComfyUI Desktop can be changed in
  "ComfyUI in use" (empty field = detected automatically, the detected value is shown greyed out).
- **Doctor – two ComfyUIs on one machine** (Desktop, portable, from git): the Doctor asks the running ComfyUI for its folder and
  warns when a DIFFERENT install answers on the port – on the configured port or on another one.
- **Doctor opens faster:** the checks that start ComfyUI's Python run side by side and are prepared in the background at start-up
  (first open ~24 s → under 1 s).
- **Doctor – delete model weights:** installed models get a 🗑 button (LTX-2.5, VideoMaMa, MatAnyone2, ViTMatte, Sapiens2,
  MiniMax-Remover, LaMa). It lists every file with its size first and deletes only the weights – ComfyUI nodes stay; the stage that
  needs the model is then locked. SAM 3.1, CoTracker3 and BiRefNet_HR-matting / Lucida have no bin.
- **BiRefNet_HR-matting / Lucida is now the required stage-5 edge engine** (MIT weights, included in "Install all missing");
  ViTMatte (non-commercial weights) is optional.
- **"Propose band (Sapiens2)"** is always shown under "👁 band preview" in stages 3 / 4 / 5 / 7, with a new icon; without the
  model it is greyed out with a hint to install it in the Doctor.
- **Report a problem:** after "Send" the window closes and a confirmation with OK opens (before, the status line was out of view).
- **Update window:** a copy downloaded as a source ZIP gets a link to the new ZIP and to the installer instead of "git pull";
  a git copy is told to start the new `start_v<version>.bat`.

## 0.35 – 2026-10-22
- **Final Touch (stage 8):** paint corrections over any computed alpha – add / remove / eraser with pen pressure, kept as strokes
  per frame; black / white / gamma / erode / blur and motion blur whose strength is measured on the plate; export source "Final Touch".
- **One edge band in every stage with a band** (3 MatAnyone2, 4 VideoMaMa, 5 ViTMatte / BiRefNet, 7 LTX-2.5): the sliders size the
  band, band points tracked by CoTracker3 shape it, inner / outer feathers blend into the core, preview = dashed band lines.
- **Shared object band:** one set of band points per object, read by every stage with its own sliders; "detach" gives a stage its
  own band, "set as shared" makes it the object's band. Older projects are migrated on opening.
- **Stage 5 engine:** ViTMatte or BiRefNet (arrow next to the stage); a preview of a few frames is kept per engine.
- **Deflicker:** one button with settings from a measurement of the plate, 1024 px preview, no ghosts of moving objects, choose
  the folder of the EXR output. Large plates no longer run out of memory; alignment limits its workers by free RAM.
- **Report a problem:** an anonymised report you see in full and agree to before it is sent.
- **Faster:** stage 3 band lines 1.3 s → 0.2 s per new frame (the mask 1+2 is saved right after stage 1); stepping frames in
  stage 5 no longer unloads the ComfyUI models.
- **Fixed:** the eye of the selected object hides every mask overlay, stage previews included; ← / → step frames even when a slider
  has the focus; the Alpha view is black and white.

## 0.32 – 2026-10-18
- **Video plates:** an .mp4 / .mov / .mkv / .avi / .mxf file given as a plate (project wizard, Manage plates, reopening a project)
  is decoded once into a PNG sequence in `<shot>/matte_desk/source/<name>/` (8- or 16-bit like the source) and used everywhere.
  Before, "Proxy" of a video plate failed with "SyntaxError … is not valid JSON". Projects that stored the video path are fixed at "Proxy".
- **Project wizard:** a file button 🎞️ next to every plate's folder button – pick a video, or one frame of a sequence (the whole
  sequence is used). Clear plate, backlit and depth can be videos too.
- **Update window:** the release notes are plain text and scroll (at most 40 % of the window height).

## 0.31 – 2026-10-17
- **Windows installer** (`MatteDesk-0.31-setup.exe` in Releases): one file with its own Python and all dependencies, installs for
  your user only (no admin rights), Start-menu / desktop shortcut, uninstall in Windows Settings → Apps.
- **App window:** MatteDesk opens in its own window without an address bar in your default browser (Chrome, Edge, Brave, Comet…
  as an app window; Firefox as a tab with a tray icon; Edge when nothing is detected), with no browser prompts. Switch in the Doctor.
- **"Do you already have ComfyUI?"** – Yes: found automatically (a running ComfyUI with its port and Python, ComfyUI Desktop,
  portable or from git); No: downloads the official **ComfyUI portable** (resumable, SHA-256 checked) into a folder you choose.
- **ComfyUI portable** is a supported variant everywhere: Doctor, node installs via its `python_embeded`, autostart like `run_nvidia_gpu.bat`.
- **Downloads** of all models resume after an interruption and are checked against the SHA-256 published by Hugging Face / GitHub.
- **Updates:** checked at start (at most once a day) and with "Check for updates" in About; a short list of changes, a link to this
  changelog and **Update** (downloads and runs the new setup, settings stay). Can be switched off in the Doctor.
- The source ZIP points to the installer (`INSTALL_WINDOWS.txt`, hint in `start_v….bat`); the shortcut offers to stop an older
  MatteDesk server still running.
- **"👁 Preview frames"** in stages 3 MatAnyone, 4 VideoMaMa and 5 ViTMatte: a few frames around the current one before the
  long run on the whole shot; never a stage result (no version, nothing unlocked).
- **Edge sliders, the same everywhere** (MatAnyone, VideoMaMa, ViTMatte): outer band, core inset – the engine replaces the
  hard core edge in the band – and **inset feather** (soft blend into the core). The band updates instantly while a slider
  is dragged, also with the preview switched off; sliders never start a model.
- ViTMatte and VideoMaMa open right after stages 1 + 2 (their base is chosen inside the stage); bases without a result are
  disabled. ViTMatte "whole outline" is the default zone; without exclusions its area comes straight from the core.
- "Mask: …" label over the image (which mask is shown, version and frames); "Run again" when a stage has a result;
  "Check for updates" in About; the cut-out view switches band previews off; eye on the selected object in Objects.
- Fixed: previews disappearing while scrubbing the timeline, the ViTMatte frame preview pasting the hard SAM3 core edge,
  an empty white cut-out outside a version's frames, false "different version" of our nodes, overlapping notes.
- Fixed: "Cancel" now stops MatAnyone in ComfyUI between frames (MatAnyone2-Keyframes 1.2.2; before, the node finished the
  cancelled pass and new runs failed with "ComfyUI busy"); a backlit / clear plate of another resolution than the beauty
  (e.g. from another shot) is never used (QA of every stage crashed), rejected when set and marked ⚠ in stage 0.

## 0.3 – first public release
