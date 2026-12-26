# Design

The look of this site, so new pages match it. It leads with motion and 3D, backed by vibrant colour and bold type.

## Color
| Name | Value | Role |
|---|---|---|
| blue | #1D3BF2 | opening screen, menu, Projects, links |
| yellow | #FFD21F | main buttons on blue and navy, About, Contact, chart bars |
| navy | #0A1230 | headings, thick rules, dark blocks |
| pale | #DDE6FF | light blocks |
| paper | #FDFDFF | page background |
| ink | #1E2732 | body text |
| soft | #4F5B68 | secondary text on paper |

Yellow is never used for text on a light background.

## Type
- Archivo for everything. Headings are heavy (680 to 850) and slightly wide; body text is 17px with 1.6 line height, 62 characters wide at most.

## Layout
- The home page opens with the name across the full width and the 3D core below it.
- Sections are full-width blocks of one colour. Rules are 3px navy. Buttons are pills; everything else has square corners.
- Two-column grids become one column under 920px.

## Motion
- The name rises once on load. The core turns with scrolling and can be dragged. The accuracy bars grow once.
- Research is a scroll story: a crack grows, then nanoparticles fill its path and it stops.
- Pictures and big words settle into place as they come up the screen (CSS scroll-driven animation; browsers without it show the finished page).
- Nothing moves when the visitor prefers reduced motion.

## Pictures
- `img/core-blue.webp` is the still image of the 3D core.
- `real-*` are cutouts from Robo Tech Valley videos, with the video linked beside them. `rover` and `air-leak` are 3D illustrations made with Gemini on the site blue or yellow. Illustrations are labelled as illustrations, and text never covers the subject of a picture.
- Bars and numbers come only from the papers.
