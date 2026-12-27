import { expect, test, vi } from 'vitest';
import { CubeModel } from './cube3d';
import cubeJson from './mock/cube.json';
import { Player } from './player';
import { SolveModel } from './solve-model';
import type { Detail } from './types';

const cube = new CubeModel(cubeJson);
const detail = {
  id: 'a', time: 3, penalty: '', video: '/video/a.mp4', video_offset: 8, record: { inspection: 8 },
  moves: [{ move: 'R', start: 0.5, end: 0.8 }, { move: 'U', start: 2.8, end: 3.1 }],
} as unknown as Detail;

/** A video 11 s long that is done with a jump when told to. */
function setup() {
  const video = {
    duration: 11, currentTime: 0, seeking: false, ended: false, readyState: 4, playbackRate: 1,
    play: vi.fn(() => Promise.resolve()), pause: vi.fn(),
  };
  const player = new Player();
  player.setModel(new SolveModel(detail, 'moves', cube));
  player.setVideo(video as unknown as HTMLVideoElement);
  player.videoReady();
  return { video, player, frame: (ms: number) => (player as unknown as { frame(now: number): void }).frame(ms) };
}
const shown = (player: Player) => {
  let at = NaN;
  player.onDraw((t) => (at = t))();
  return at;
};

test('a solve opens, and rewinds, at the start of the inspection', () => {
  vi.stubGlobal('requestAnimationFrame', () => 0);
  const { video, player } = setup();
  expect([shown(player), video.currentTime, player.view.before]).toEqual([-8, 0, true]);
  player.seek(2);
  expect([video.currentTime, player.view.before]).toEqual([10, false]);
  player.toStart();
  expect([shown(player), video.currentTime]).toEqual([-8, 0]);
  player.seekIndex(0); // "before the first move" is the start of the solve, not of the video
  expect([shown(player), video.currentTime]).toEqual([0, 8]);
});

test('dragging sends the video only to the newest place', () => {
  const { video, player } = setup();
  player.drag(-3);
  expect(video.currentTime).toBe(5);
  video.seeking = true;
  player.drag(-2);
  player.drag(1);
  expect([video.currentTime, shown(player)]).toEqual([5, 1]); // the cube does not wait
  video.seeking = false;
  player.videoSeeked();
  expect(video.currentTime).toBe(9);
  player.videoSeeked();
  expect(video.currentTime).toBe(9);
});

test('the clock keeps to the video, and ends the solve without it', () => {
  vi.stubGlobal('requestAnimationFrame', () => 0);
  const { video, player, frame } = setup();
  player.setPlaying(true);
  frame(1000);
  video.currentTime = 0.01;
  frame(1016);
  expect(shown(player)).toBeCloseTo(-7.985, 2); // runs between the video's pictures
  video.currentTime = 4;
  frame(1032);
  expect(shown(player)).toBeCloseTo(-4); // far off: jumps to it
  video.readyState = 2;
  frame(1132);
  expect(shown(player)).toBeCloseTo(-4); // waits for it
  Object.assign(video, { readyState: 4, currentTime: 11, ended: true });
  player.seek(2.99);
  video.play.mockClear();
  frame(1232);
  expect(shown(player)).toBeCloseTo(3.09); // past the last picture the moves go on
  frame(1532);
  expect([player.view.playing, shown(player)]).toEqual([false, player['model']!.tMax]);
  player.setPlaying(true); // from the end: again from the inspection
  expect([shown(player), video.play.mock.calls.length]).toEqual([-8, 1]);
});

test('a pause told late does not stop what was started since', () => {
  vi.stubGlobal('requestAnimationFrame', () => 0);
  const { video, player } = setup();
  player.setPlaying(true);
  player.setPlaying(false);
  player.setPlaying(true);
  player.videoPaused(); // of the pause before, while the video plays
  expect(player.view.playing).toBe(true);
  Object.assign(video, { paused: true }); // the Mac's own pause key
  player.videoPaused();
  expect(player.view.playing).toBe(false);
});
