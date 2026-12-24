// The cube, the video, the copy buttons and the dark / light toggle. Everything on the page works
// without this except those four; heal.js moves the healing section.
const $ = (id) => document.getElementById(id);
const still = window.matchMedia('(prefers-reduced-motion: reduce)');

// ---- dark and light ---------------------------------------------------------------------------
// theme.js set the mode before the page was drawn: the visitor's choice, else the system's.

const root = document.documentElement;
function nameToggle() {
  $('theme').setAttribute('aria-label', root.dataset.theme === 'dark' ? 'Switch to light mode' : 'Switch to dark mode');
}
$('theme').addEventListener('click', () => {
  setTheme(root.dataset.theme === 'dark' ? 'light' : 'dark', true);
  nameToggle();
});
window.addEventListener('themechange', nameToggle);
nameToggle();

// ---- the install commands ---------------------------------------------------------------------

for (const button of document.querySelectorAll('.copy')) {
  const command = button.previousElementSibling;
  let back;
  button.addEventListener('click', async () => {
    let said = 'Copied';
    try {
      await navigator.clipboard.writeText(command.textContent);
    } catch {
      getSelection().selectAllChildren(command); // not allowed: ready for Cmd C
      said = 'Press \u2318C';
    }
    button.textContent = said;
    clearTimeout(back);
    back = setTimeout(() => (button.textContent = 'Copy'), 1600);
  });
}

// ---- the cube: a recorded solve, turn by turn at the speed it was done ------------------------
// STATES[k]: the 27 stickers in sight (top, front, right) after k turns; TIMES[k]: when turn k + 1
// began, in seconds.

const TIMES = [0,0.0,0.16,0.66,1.01,2.01,2.36,2.47,2.6,2.63,2.84,3.03,3.13,3.24,3.97,4.2,4.33,4.43,4.54,4.73,4.97,5.32,5.5,5.61,5.71,5.83,6.17,8.03,8.16,8.41,8.47,8.54,8.61,8.79,9.04,9.13,9.17,9.27,9.82,10.01,10.33,10.44,10.54,10.63,10.81,11.01,11.1,11.2,11.54,12.11,12.21,12.31,12.4,12.53,12.6,12.73,12.84,12.97,13.11,13.11,13.91,14.71,14.76,14.84,14.9,15.2,15.26,15.36,15.46,15.53,15.61,15.77,15.96,16.07,16.2];
const STATES = 'URDLLDFURUFBRBDRRBUBBUUBLFF FBUUDBLDRBDBFBRURRURDLLDFUR FBUUDBBFUBDBBBRURRDDRRLUULF FBDUDFBFLBRRDBRBBUDDURLBULU BUFFDBLFDFLLDBRBBUBRRRLBULU FFLFDBLFDFLBDBDBBDBRRRLBULU DFLBDFLFFUDUDBDBBDDLRRLBULU DFRBDBLFUBDUBBDDDUDLRRLUULB RBUFDFDBLDLRBBDDDUFLBRLUULB RBLFDFDBBRDULBDDBDFLURLFULL DFRBDBBFLBDULBDDBDRDURLFULL RBLFDFDBBRDURLFULLFLURFDLFL RBDFDLDBBUFLDLLRRUFLLRFFLFB DLBBDBRFDFLLDLLRRUFRRRFFLFB DLRBDFRFBRDFRLLULLFRURFDLFL RBDFDLBFRDFLRLLULLRDFRFDLFL DLRBDFRFBRDFRLLULLFRURFDLFL FLRRDFLFBRDFRLLULLFRUUFDBFL RFBLDFFRLFRURLLULLUBDUFDBFL DFBBDFFRLFRURLLULLRBDLFDFFL FBDRDFLFBRDLRLLULLFRULFDFFL DFBBDFFRLFRURLLULLRBDLFDFFL BFLFDRDBFRBDLFDFFLBDDLRFRRR LRFFDBBFDBDDLFDFFLRDLLRFRRR RRFLDBRFDBDDLFDFFLBDLURFURR FBDRDFRLRBDLLFDFFLUDDURFURR LBDFDFDLRBDLLFDFFLFDDRRFRRR DFRBDLLFDFDDLFDFFLFRRRRFRRR LBDFDFDLRBDLLFDFFLFDDRRFRRR DFRBDLLFDFDDLFDFFLFRRRRFRRR LBDFDFDLRBDLLFDFFLFDDRRFRRR LBDFDFDLRFLBFFDLDLFDURRURRF DFRBDLLFDFDUFFDLDLFRRRRURRF DFDBDFLFFUDLDFDFFLFRRRRLRRD LBDFDFFFDBLBRLLULLUDLDFDFFL DFDBDFLFFUDLRLLULLFRRDFDFFL FFDDDFFFFUDLRLLULLRRRUFDUFL FDFFDFFFDBLLRLLULLUDLUFDUFL DDFBDFDFDBLLRLLULLFDLFFDFFL DBDFDDDFFDLBBBBBBBBLLRLLULL DFDFDBFDDRDRBBBBBBDLBRLLULL FFDDDFDBDFDLBBBBBBRDRRLLULL RFDRDFUBDFDLBBBBBBFDRULLULL URRBDFDFDBLDBBBBBBFDLULLULL FRRDDFLFDBLDBBBBBBUDLBLLDLL RFDRDFFDLUDLBLLDLLDLFFFDFFR RFFRDDFDRDBULLDLLLDLFFFUFFU FRRDDFRDFLLDLLDLLLDBUFFUFFU FRDDDFRDBDDLLLLLLLDBRFFFFFF RDFDDRBFDBDLLLLLLLDDLFFFFFF RDLDDFBFFLLBLLDLLLDDUFFUFFU BDRFDDFFLDLFLLDLLLLLBFFUFFU BDFFDRFFDFDLLLLDLLLLRFFDFFL FRDDDFBFFLLRLLLDLLDDUFFDFFL FRBDDBBFFRLLLLLLLDDDDFFFFFF FRBDDBRRRBLLFLLFLDFFDFFDFFD FRRDDDRRLDLFLLFLLBFFBFFUFFU RDFRDRLDRDDLLLFLLBDLFFFUFFU RDDRDDLDDLFBDLLDLLDLFFFRFFR DDDDDDRRLDLFDLLDLLFFBFFRFFR DDDDDDDDDFLFLLLLLLBRRFFFFFF DDDDDDDDDLFBLLLLLLFLFFFFFFF DDBDDBDDRBLLFLLLLLFLDFFDFFD RDDBDDBDDBRRFLLLLLUBLFFDFFD RDLBDDBDDLFBLLRLLRUBFFFFFFF DDBDDBLDRBLLLLRLLRDLDFFFFFF DDDDDDLDULRRLLLBLLDLBFFBFFR DDDDDDRRBLRRDLLULLFFDFFLRBB DDDDDLRRBUDLLLRLLRFFLFFFRBF RDDRDDBLDBBFLLRLLRUDLFFFRBF RDDRDDBLLFRRBLLBLLUDDFFDRBD DDLDDLRRBUDDBLLBLLFFLFFDRBD DDUDDURRFDLLDLLUBBFFLFFLRBB DDUDDUDDULLLLLLBBBLLBFFBFFR DDDDDDDDDBBBLLLLLLLLLFFFFFF DDDDDDDDDLLLLLLLLLFFFFFFFFF'.split(' ');
const COLOURS = {"U": "#ffffff", "R": "#c3202f", "F": "#12a150", "D": "#ffd21e", "L": "#ff6a13", "B": "#1257d0"};
const stickers = document.querySelectorAll('.sticker');
const last = STATES.length - 1;
let turn = 22, next = null;

function step() {
  turn = turn >= last ? 1 : turn + 1;
  stickers.forEach((s, i) => {
    const colour = COLOURS[STATES[turn][i]];
    s.setAttribute('fill', colour);
    s.setAttribute('stroke', colour);
  });
  next = setTimeout(step, turn >= last ? 2600 : Math.max(110, 1000 * (TIMES[turn] - TIMES[turn - 1])));
}
function playCube(on) {
  clearTimeout(next);
  next = on ? setTimeout(step, 500) : null;
  $('cube').setAttribute('aria-label', on ? 'Pause the cube' : 'Play the cube');
}
$('cube').addEventListener('click', () => playCube(next === null));

// ---- the video --------------------------------------------------------------------------------

const film = $('film');
function nameFilm() {
  $('film-button').setAttribute('aria-label', film.paused ? 'Play the video' : 'Pause the video');
  $('film-button').classList.toggle('playing', !film.paused);
}
film.addEventListener('play', nameFilm);
film.addEventListener('pause', nameFilm);
const playFilm = () => film.play().catch(() => {}); // a browser may refuse: the button plays it
$('film-button').addEventListener('click', () => (film.paused ? playFilm() : film.pause()));

// Both play by themselves unless the visitor asked for less motion.
function follow() {
  playCube(!still.matches);
  if (still.matches) film.pause();
  else playFilm();
}
still.addEventListener('change', follow);
follow();
