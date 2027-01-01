# Archive

The one-off scripts that made the symbol cutouts in `assets/symbols` and the
detailed God Emissaries strip. They are kept as a record of how each symbol was
made, and are not maintained: they expect downloaded wiki images and upscaled
copies in folders that are not in this repo, so most do not run as they are.

- `trace.py`: hand-traced RS3 desert symbols and the simple Sliske mask
- `sp4.py`, `sp5.py`: symbols from the Old School RuneScape Wiki
- `sprites.py`, `sprites2.py`, `sprites3.py`: all other symbols
- `lines.py`: enlarged guides for the tracing
- `strip.py`: the God Emissaries strip
- `fronts.py`: Bik, Ful, Jas and Wen in the style of the Elder God Wars promo
  art; needs the wiki images
- `repair.py`: removes upscaling flaws from Armadyl and Saradomin. Runs on its own
- `smooth.py`: the smoothed OSRS Ralos; needs the wiki images. Also makes a
  smoothed Ranul, which is not used
- `entity.py`: draws the symbol of the Entity. Runs on its own
- `circles.py`: draws the symbols of Mah, the Menaphite Pantheon and Void. Runs on its own
- `more_gods.py`: draws Birman, Death, the Dragonkin with their factions and compass star, Gara-Dul,
  Hanalan, the Karamjan gods, Kharazi, Loarnab, Lowerniel Drakan, the Queen of Ashes, Raharni, Shaika and Skargaroth. Runs on its own
- `houses_clans.py`: the vampyre houses and the elven clans; needs the wiki images
- `tribes_ham.py`: the goblin tribes and Humans Against Monsters; needs the wiki images
- `sculpt.py`: redesigned Ralos and Ranul symbols, not used
- `build.py`, `render.py`: the first versions of the renderer, used by the others

Some of these write names with an ending, such as `Bik_front` or `Armadyl_fixed`.
The versions that were chosen now have the plain name. The smoothed Ralos is in
`assets/thread`.
