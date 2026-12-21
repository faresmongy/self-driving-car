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
