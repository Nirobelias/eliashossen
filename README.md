# eliashossen

Academic website of Md Elias Hossen, mechanical engineer and Ph.D. student at Louisiana Tech University.

Live at https://nirobelias.github.io/eliashossen/

- `index.html` is the main page. Papers are listed in the `papers` array in the script at the bottom. The pictures `img/paper-rice.webp` and `img/paper-stroke.webp` are figures from the 2026 papers.
- `lab.html` and `lab.js` are the [try it page](https://nirobelias.github.io/eliashossen/lab.html). Its models and sample pictures are in `try/`. They come from [bangla-anpr](https://github.com/Nirobelias/bangla-anpr), [mlot-collision-avoidance](https://github.com/Nirobelias/mlot-collision-avoidance) and [print-defect-monitor](https://github.com/Nirobelias/print-defect-monitor), and run in the visitor's browser with ONNX Runtime Web.

`img/real-*.webp` are frames from Robo Tech Valley's YouTube videos with the background removed: the [exoskeleton hand](https://www.youtube.com/watch?v=REC4phBh6pU) and the [robotic arm](https://www.youtube.com/watch?v=p3fZkZ22LaU).

The other pictures in img/ and the cover and print photos in try/ are illustrations made with Gemini, and the pages label them that way.

The 3D concrete core on the home page is core3d.js, built from build/core3d.src.js with three.js (MIT licence, notice kept in the file) and esbuild.

Fonts are Newsreader, Archivo, Source Serif 4 and Hind Siliguri, all under the SIL Open Font License.
