//! Terminal Tetris. Controls: arrows or a/d move, down/s soft drop, up/x rotate clockwise, z rotate counter-clockwise,
//! space hard drop, r restart, q quit.

use std::collections::VecDeque;
use std::io::{stdout, Write};
use std::time::{Duration, Instant};

use crossterm::cursor::{Hide, MoveTo, Show};
use crossterm::event::{poll, read, Event, KeyCode, KeyEventKind, KeyModifiers};
use crossterm::terminal::{disable_raw_mode, enable_raw_mode, Clear, ClearType, EnterAlternateScreen, LeaveAlternateScreen};
use crossterm::{execute, queue};

use tetris_core::piece::{self, NAMES};
use tetris_core::{Action, Game, H, W};

const TICK: Duration = Duration::from_millis(33); // about 30 frames per second
const GRAVITY_FRAMES: u32 = 15; // one row every half second
const MAX_QUEUED: usize = 3;

/// 256-colour codes for I O T S Z J L.
const COLORS: [u8; 7] = [51, 226, 129, 46, 196, 21, 208];

/// Restores the terminal even if the program panics.
struct Terminal;

impl Terminal {
    fn new() -> std::io::Result<Terminal> {
        enable_raw_mode()?;
        execute!(stdout(), EnterAlternateScreen, Hide, Clear(ClearType::All))?;
        Ok(Terminal)
    }
}

impl Drop for Terminal {
    fn drop(&mut self) {
        let _ = execute!(stdout(), Show, LeaveAlternateScreen);
        let _ = disable_raw_mode();
    }
}

fn seed_from_clock() -> u64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_nanos() as u64).unwrap_or(1)
}

/// A coloured two-character block for piece id `value` (1..=7).
fn glyph(out: &mut String, value: u8, block: &str) {
    out.push_str(&format!("\x1b[38;5;{}m{block}\x1b[0m", COLORS[(value - 1) as usize]));
}

fn cell(out: &mut String, value: u8) {
    if value == 0 {
        out.push_str(" .");
    } else {
        glyph(out, value, "██");
    }
}

fn draw(game: &Game, best: u32, paused: bool) -> std::io::Result<()> {
    let board = game.board();
    let mask = game.piece_mask();
    let ghost = game.ghost_mask();

    let mut next = [[0u8; 4]; 2];
    for (r, c) in piece::cells(game.next(), 0) {
        if (r as usize) < 2 {
            next[r as usize][c as usize] = game.next() + 1;
        }
    }

    let mut out = String::new();
    for r in 0..H {
        out.push_str("  │");
        for c in 0..W {
            if mask[r][c] != 0 {
                cell(&mut out, mask[r][c]);
            } else if board[r][c] != 0 {
                cell(&mut out, board[r][c]);
            } else if ghost[r][c] != 0 && !game.done {
                glyph(&mut out, ghost[r][c], "▒▒"); // outline of where the falling piece would land
            } else {
                cell(&mut out, 0);
            }
        }
        out.push('│');
        match r {
            1 => out.push_str(&format!("   Next: {}", NAMES[game.next() as usize])),
            3 | 4 => {
                out.push_str("   ");
                for &v in &next[r - 3] {
                    cell(&mut out, v);
                }
            }
            7 => out.push_str(&format!("   Score  {}", game.score)),
            8 => out.push_str(&format!("   Best   {}", best)),
            9 => out.push_str(&format!("   Lines  {}", game.lines)),
            10 => out.push_str(&format!("   Level  {}", game.level())),
            11 => out.push_str(&format!("   Speed  {:.1} frames/row", game.gravity_frames())),
            13 => out.push_str("   ←/→ a/d  move"),
            14 => out.push_str("   ↓ s      soft drop"),
            15 => out.push_str("   ↑ x      rotate cw"),
            16 => out.push_str("   z        rotate ccw"),
            17 => out.push_str("   space    hard drop"),
            18 => out.push_str("   p pause, r restart, q quit"),
            _ => {}
        }
        out.push_str("\x1b[K\r\n");
    }
    out.push_str("  └");
    out.push_str(&"──".repeat(W));
    out.push_str("┘\r\n");
    if game.done {
        out.push_str(&format!("  GAME OVER, score {}. Press r to play again or q to quit.\x1b[K\r\n", game.score));
    } else if paused {
        out.push_str("  PAUSED, press p to continue.\x1b[K\r\n");
    } else {
        out.push_str("\x1b[K\r\n");
    }

    let mut stdout = stdout();
    queue!(stdout, MoveTo(0, 0))?;
    stdout.write_all(out.as_bytes())?;
    stdout.flush()
}

fn main() -> std::io::Result<()> {
    let _terminal = Terminal::new()?;
    let mut game = Game::with_gravity(seed_from_clock(), GRAVITY_FRAMES);
    let mut pending: VecDeque<Action> = VecDeque::new();
    let mut paused = false;
    let mut best = 0u32;
    let mut next_tick = Instant::now() + TICK;

    loop {
        // Collect key presses until the next frame is due.
        loop {
            let now = Instant::now();
            if now >= next_tick {
                break;
            }
            if poll(next_tick - now)? {
                if let Event::Key(key) = read()? {
                    if key.kind == KeyEventKind::Release {
                        continue;
                    }
                    let action = match key.code {
                        KeyCode::Char('q') | KeyCode::Esc => return Ok(()),
                        KeyCode::Char('c') if key.modifiers.contains(KeyModifiers::CONTROL) => return Ok(()),
                        KeyCode::Char('r') => {
                            game.reset(seed_from_clock());
                            pending.clear();
                            paused = false;
                            None
                        }
                        KeyCode::Char('p') => {
                            paused = !paused;
                            pending.clear();
                            None
                        }
                        KeyCode::Left | KeyCode::Char('a') => Some(Action::Left),
                        KeyCode::Right | KeyCode::Char('d') => Some(Action::Right),
                        KeyCode::Down | KeyCode::Char('s') => Some(Action::SoftDrop),
                        KeyCode::Up | KeyCode::Char('x') => Some(Action::RotateCw),
                        KeyCode::Char('z') => Some(Action::RotateCcw),
                        KeyCode::Char(' ') => Some(Action::HardDrop),
                        _ => None,
                    };
                    if let Some(a) = action {
                        if pending.len() < MAX_QUEUED {
                            pending.push_back(a);
                        }
                    }
                }
            }
        }
        next_tick += TICK;

        if !paused {
            game.step(pending.pop_front().unwrap_or(Action::Noop));
            best = best.max(game.score);
        }
        draw(&game, best, paused)?;
    }
}
