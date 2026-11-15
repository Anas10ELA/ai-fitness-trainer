"""One isolated local upload review: normalize, pose, phase, set, render, report."""
import argparse
import json
from pathlib import Path
import subprocess

import cv2
import numpy as np

from server.review_store import ROOT, MAX_SECONDS, read_status, write_status
from offline_analysis.rep_assessment import add_repetition_assessments


def transcode(arguments, timeout=180):
    import imageio_ffmpeg
    executable = imageio_ffmpeg.get_ffmpeg_exe()
    result = subprocess.run([executable, '-hide_banner', '-loglevel', 'error', '-nostdin', '-n',
                             '-threads', '2', *arguments], capture_output=True, timeout=timeout)
    if result.returncode:
        raise ValueError('Video decoding or encoding failed. Try an MP4 exported in H.264 format.')


def normalize(source, destination, rotation):
    cap = cv2.VideoCapture(str(source))
    try:
        fps, count = cap.get(cv2.CAP_PROP_FPS), cap.get(cv2.CAP_PROP_FRAME_COUNT)
        width, height = cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
        if not cap.isOpened() or not np.isfinite([fps, count, width, height]).all() or min(fps, count, width, height) <= 0:
            raise ValueError('This video could not be read. Try an MP4 exported in H.264 format.')
        if count/fps > MAX_SECONDS + .25 or width*height > 3840*2160:
            raise ValueError('Use a clip up to 2 minutes and 4K resolution.')
    finally:
        cap.release()
    filters = []
    if rotation in ('90', '180', '270'):
        filters.append({'90': 'transpose=clock', '180': 'hflip,vflip', '270': 'transpose=cclock'}[rotation])
    filters += ['fps=15', 'scale=960:960:force_original_aspect_ratio=decrease:force_divisible_by=2', 'setsar=1']
    arguments = ['-protocol_whitelist', 'file,pipe']
    if rotation != 'auto':
        arguments += ['-noautorotate']
    arguments += ['-i', str(source), '-map', '0:v:0', '-an', '-sn', '-dn', '-vf', ','.join(filters),
                  '-t', str(MAX_SECONDS+1), '-frames:v', str((MAX_SECONDS+1)*15),
                  '-c:v', 'libx264', '-preset', 'fast', '-crf', '19', '-pix_fmt', 'yuv420p',
                  '-metadata:s:v:0', 'rotate=0', '-movflags', '+faststart', str(destination)]
    transcode(arguments)
    cap = cv2.VideoCapture(str(destination))
    try:
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if count < 15 or count > MAX_SECONDS*15:
            raise ValueError('Use a video between 1 second and 2 minutes long.')
        return count
    finally:
        cap.release()


PHASE_LABELS = {'pullup': ('Ascent', 'Top interval', 'Descent'),
                'pushup': ('Descent', 'Bottom interval', 'Ascent'),
                'squat': ('Descent', 'Bottom interval', 'Ascent')}


def build_report(folder, prediction, sessions, exercise='pullup'):
    folder = Path(folder)
    with np.load(folder/'sessions.npz', allow_pickle=False) as saved:
        bounds = saved['predicted_rep_seconds']
        indices, set_ids = saved['predicted_rep_rows'], saved['set_ids']
    reps = []
    for i, (times, rows) in enumerate(zip(bounds, indices), 1):
        a,b,c,d = [float(x) for x in times]
        rep = dict(number=i, set_id=int(set_ids[rows[0]]), start_sec=a, end_sec=d, duration_sec=d-a,
                   # Exercise-neutral phase durations: leaving rest, the turn, coming back.
                   departure_sec=b-a, turn_sec=c-b, return_sec=d-c,
                   quality_status='not_assessed', quality_score=None)
        if exercise == 'pullup':
            # Kept for stored reports and older readers.
            rep.update(ascent_sec=b-a, top_interval_sec=c-b, descent_sec=d-c)
        reps.append(rep)
    mean = float(np.mean([r['duration_sec'] for r in reps])) if reps else None
    if reps:
        summary = (f'{len(reps)} complete movement cycles detected. '
                   f'Average duration: {mean:.1f} seconds. '
                   'Timing measured; form quality not yet assessed.')
    else:
        summary = ('No complete movement cycle confirmed. '
                  'That does not mean you performed no repetitions. '
                  + ('A clearer full-body recording with the bar visible is needed for review.'
                     if exercise == 'pullup' else
                     'A clearer full-body recording, feet visible, that starts and ends standing is needed for review.'
                     if exercise == 'squat' else
                     'A clearer side-on recording that starts and ends with straight arms is needed for review.'))
    report = dict(version='upload_review_v3', exercise=exercise, phase_labels=list(PHASE_LABELS[exercise]),
        completed_cycles=len(reps),
        average_cycle_sec=mean, visible_arm_coverage=prediction['pose_coverage'], reps=reps,
        set_events=sessions['events'], uncounted_segments=sessions['rejected_cycles'],
        quality_score=None, reference_comparison='not_available', summary=summary,
        assessment_status='timing_only' if reps else 'insufficient_evidence',
        audio_ready=False, model_sha256=prediction['model_sha256'], arm=prediction.get('arm'),
        warnings=['Experimental movement review, not a certified form or injury assessment.',
                  ('The session end detector is conservative and can confirm the end late.'
                   if exercise == 'pullup' else
                   ('Phases follow hip height only' if exercise == 'squat' else 'Phases follow the elbow angle only')
                   + '; a cycle cut by the start or end of the clip is not counted.'),
                  'No approved reference comparison or per-repetition quality score yet.',
                  'Single visible athlete required. Occlusion or camera movement can affect results.',
                  'Video is normalized to 15 FPS; original audio is omitted.'],
        privacy='Processed locally. Not added to training data.')
    return add_repetition_assessments(report, folder)


def run(folder):
    folder = Path(folder).resolve()
    data = read_status(folder)
    def stage(name, percent):
        write_status(folder, status='processing', stage=name, progress=percent)
    stage('preparing_video', 8)
    frames = normalize(folder/'source.mp4', folder/'normalized.mp4', data['rotation'])
    stage('loading_models', 20)
    exercise = data.get('exercise', 'pullup')
    from scripts.extract_keypoints import KeypointExtractor
    from scripts.render_pullup_phase_replay import render
    from scripts.audit_exercise_collection import sha256
    extractor = KeypointExtractor(skip=1)
    stage('tracking_movement', 35)
    pose = extractor.extract(str(folder/'normalized.mp4'), refine=True)   # lock the person, tight box per frame
    if pose is None:
        raise ValueError('No consistent athlete pose was found. Use a clear, stationary, full-body recording.')
    # Adds two-pass smoothed keypoints for measuring and drawing. The phase
    # model below still reads the causal 'keypoints' it was trained on.
    from offline_analysis.smoothing import add_rts_to_pose
    pose = add_rts_to_pose(pose, cfr_fps=15)
    np.savez_compressed(folder/'pose.npz', **pose)
    stage('analysing_repetitions', 65)
    if exercise in ('pushup', 'squat'):
        from scripts.predict_pushup_phases import analyse
        prediction, sessions = analyse(folder/'pose.npz', folder/'prediction.npz', folder/'sessions.npz',
                                       cfr_fps=15, exercise=exercise)
    else:
        from scripts.predict_pullup_phases import predict_file
        from scripts.detect_pullup_sets import detect
        checkpoint = ROOT/'results/pullup_phase_v1/model.pt'
        prediction = predict_file(folder/'pose.npz', checkpoint, folder/'prediction.npz', cfr_fps=15)
        sessions = detect(folder/'pose.npz', folder/'prediction.npz', folder/'sessions.npz')
    # Compare before rendering: the video draws the per-joint reference bands.
    report = build_report(folder, prediction, sessions, exercise)
    stage('comparing_reference', 72)
    from offline_analysis.upload_reference import compare_upload
    bands = folder/'reference_bands.npz'
    report = compare_upload(report, folder, data.get('reference_selection'), overlay_path=bands)
    # The validated form check colours the video when it ran; otherwise the
    # selected reference's spread bands do (if any).
    from offline_analysis.form_norms import write_form_overlay
    form_bands = folder/'form_bands.npz'
    if write_form_overlay(report, folder, form_bands):
        bands = form_bands
    stage('rendering_review', 78)
    render(folder/'normalized.mp4', folder/'pose.npz', folder/'prediction.npz', folder/'overlay.mp4',
           cfr_fps=15, sessions=folder/'sessions.npz', overlay=bands if bands.exists() else None,
           exercise=exercise)
    transcode(['-i', str(folder/'overlay.mp4'), '-an', '-c:v', 'libx264', '-preset', 'fast',
               '-crf', '22', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(folder/'review.mp4')])
    (folder/'poster.jpg').write_bytes((folder/'overlay.jpg').read_bytes())
    report.update(source_sha256=sha256(folder/'source.mp4'), normalized_frames=frames,
                  pose_frames=len(pose['frame_ids']), sampling='ffmpeg_timestamp_based_15hz')
    stage('preparing_report', 95)
    (folder/'report.json').write_text(json.dumps(report, indent=2, allow_nan=False), encoding='utf-8')
    write_status(folder, status='completed', stage='completed', progress=100)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--job-dir', required=True, type=Path)
    args = parser.parse_args()
    try:
        run(args.job_dir)
    except Exception as exc:
        import traceback
        traceback.print_exc()
        message = str(exc) if isinstance(exc, ValueError) else 'Review processing failed. See the local worker log.'
        write_status(args.job_dir, status='failed', stage='failed', error=message[:400])
        raise SystemExit(1)
