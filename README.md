# RakoAI
مشروع قيادة سيارات بالذكاء الاصطناعي بايثون

الذكاء الاصطناعي - التعلم العميق
مشروع تعليم السيارات على القيادة الآلية باستخدام الشبكات العصبية

كيف يعمل البرنامج ؟
تهيئة البيئة: يتم إعداد البيئة (مثل الطريق والسيارة) باستخدام فئة World وRoad.
تكوين الشبكة العصبية: يتم استخدام ملف config.txt لتحديد إعدادات NEAT، مثل عدد الأفراد في السكان، معايير اللياقة، وغيرها.
إنشاء الأفراد: يتم إنشاء مجموعة من الشبكات العصبية (الأفراد) باستخدام خوارزمية NEAT.
تقييم الأداء: يتم تشغيل كل فرد في البيئة، حيث يتم استخدام الشبكة العصبية للتحكم في السيارة. يتم تقييم أداء كل سيارة بناءً على مدى نجاحها في اجتياز الطريق.
تحديد اللياقة: يتم حساب اللياقة لكل فرد بناءً على أدائه، مثل المسافة المقطوعة أو السرعة.
التكاثر: يتم اختيار الأفراد الأفضل للتكاثر، حيث يتم دمج خصائصهم لإنشاء جيل جديد من الشبكات العصبية.
تكرار العملية: تتكرر هذه العملية لعدة أجيال، مما يسمح للخوارزمية بتحسين الشبكات العصبية بمرور الوقت.
عرض النتائج: يتم عرض أفضل الشبكات العصبية على الشاشة، مما يسمح للمستخدم بمشاهدة كيفية تطور أداء السيارات.

---

## In English

A car that learns to drive a track by itself, using NEAT neuroevolution.

The simulation is drawn with Pygame. Each car reads eight distance rays plus its own speed (nine inputs) and outputs four commands: accelerate, brake, steer left, steer right. Every generation, the networks are scored by how far they get and how fast, and the best ones breed the next generation. The NEAT settings (population size, fitness thresholds and so on) live in `config.txt`.

### Run it

```bash
pip install pygame neat-python
python main.py
```

The window shows the road, the cars and a live drawing of the best network, generation by generation. Close the window to stop.

### What the car sees and does

- **Inputs.** Eight distance sensors cast rays from the car to the edge of the road, and the car's speed is the ninth input.
- **Outputs.** Four commands: accelerate, brake, steer left, steer right.
- **Scoring.** A car earns fitness for forward progress and for speed. It is removed from the generation when it leaves the road, stops, drives backwards, or falls too far behind the best car.
- **Evolution.** The best networks of each generation breed the next through NEAT. The run stops at 20,000 generations, or when a car reaches the fitness threshold in `config.txt`.
- **On screen.** The track, the live cars, the generation number, the best score, and the best network drawn as it is.

### Requirements

Python 3.9 or newer with numpy, pygame, neat-python and scipy, all listed in `requirements.txt`. A display is needed: the simulation draws a Pygame window.

### Tests

There are no automated tests. The program opens a window and evolves for as long as it runs, which does not fit a headless CI job. The GitHub workflow checks that every module compiles and that the code passes ruff.

### Known limitations

- One fixed track, written in `road.py`. The car learns that track and does not generalise to another.
- Fitness rewards speed as well as progress, so a fast car that is about to leave the road can still score well.
- Nothing is saved between runs: the population starts again from generation zero every time, and the winning genome is not written to disk.
- The NEAT settings in `config.txt` were tuned by hand, and the repository does not include a script that searches for better ones.

## Licence

MIT; see [LICENSE](LICENSE).

## Contact

Fares Mongy · [fmongy9@gmail.com](mailto:fmongy9@gmail.com) · [LinkedIn](https://www.linkedin.com/in/fares-mongy-1ba705391)
