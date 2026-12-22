import 'package:flutter/material.dart';

import 'bmi_result_screen.dart';

void main() {
  runApp(const BmiApp());
}

class BmiApp extends StatelessWidget {
  const BmiApp({super.key});

  @override
  Widget build(BuildContext context) {
    return MaterialApp(
      debugShowCheckedModeBanner: false,
      builder: (context, child) {
        return Container(
          color: Colors.black,
          alignment: Alignment.center,
          child: ConstrainedBox(
            constraints: const BoxConstraints(maxWidth: 390, maxHeight: 820),
            child: child,
          ),
        );
      },
      home: const BmiInputScreen(),
    );
  }
}

class BmiInputScreen extends StatefulWidget {
  const BmiInputScreen({super.key});

  @override
  State<BmiInputScreen> createState() => _BmiInputScreenState();
}

class _BmiInputScreenState extends State<BmiInputScreen> {
  bool isMale = true;
  double height = 170;
  int weight = 56;
  int age = 20;

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      backgroundColor: const Color(0xFF0A0E21),
      appBar: AppBar(
        toolbarHeight: 62,
        title: const Text(
          'BMI calculator',
          style: TextStyle(fontSize: 22, fontWeight: FontWeight.bold),
        ),
        centerTitle: true,
        backgroundColor: const Color(0xFF1A1F38),
        foregroundColor: Colors.white,
        elevation: 0,
      ),
      body: SafeArea(
        child: Column(
          children: [
            const SizedBox(height: 24),

            // 1) صف النوع (FEMALE / MALE) بنفس أبعاد الصورة
            Padding(
              padding: const EdgeInsets.symmetric(horizontal: 28),
              child: Row(
                children: [
                  Expanded(
                    child: SizedBox(
                      height: 135,
                      child: _GenderCard(
                        icon: Icons.female,
                        label: 'FEMALE',
                        isSelected: !isMale,
                        onTap: () => setState(() => isMale = false),
                      ),
                    ),
                  ),
                  const SizedBox(width: 36),
                  Expanded(
                    child: SizedBox(
                      height: 135,
                      child: _GenderCard(
                        icon: Icons.male,
                        label: 'MALE',
                        isSelected: isMale,
                        onTap: () => setState(() => isMale = true),
                      ),
                    ),
                  ),
                ],
              ),
            ),

            const SizedBox(height: 28),

            // 2) كارت الطول (HEIGHT CM) بنفس أبعاد الصورة
            Padding(
              padding: const EdgeInsets.symmetric(horizontal: 28),
              child: Container(
                width: double.infinity,
                height: 155,
                padding: const EdgeInsets.symmetric(horizontal: 16),
                decoration: BoxDecoration(
                  color: const Color(0xFF1D1E33),
                  borderRadius: BorderRadius.circular(14),
                ),
                child: Column(
                  mainAxisAlignment: MainAxisAlignment.center,
                  children: [
                    const Row(
                      mainAxisAlignment: MainAxisAlignment.center,
                      crossAxisAlignment: CrossAxisAlignment.end,
                      children: [
                        Text(
                          'HEIGHT',
                          style: TextStyle(
                            color: Colors.white,
                            fontSize: 16,
                            fontWeight: FontWeight.bold,
                          ),
                        ),
                        SizedBox(width: 2),
                        Text(
                          'CM',
                          style: TextStyle(
                            color: Colors.white70,
                            fontSize: 10,
                          ),
                        ),
                      ],
                    ),
                    const SizedBox(height: 28),
                    SliderTheme(
                      data: SliderTheme.of(context).copyWith(
                        trackHeight: 2.5,
                        activeTrackColor: const Color(0xFF5E17EB),
                        inactiveTrackColor: const Color(0xFF42365E),
                        thumbColor: const Color(0xFFFF0800),
                        thumbShape: const RoundSliderThumbShape(
                          enabledThumbRadius: 6,
                        ),
                        showValueIndicator: ShowValueIndicator.alwaysVisible,
                        valueIndicatorColor: const Color(0xFFFF0800),
                        valueIndicatorTextStyle: const TextStyle(
                          color: Colors.white,
                          fontSize: 12,
                          fontWeight: FontWeight.bold,
                        ),
                      ),
                      child: Slider(
                        value: height,
                        min: 30,
                        max: 220,
                        divisions: 190,
                        label: '${height.round()}',
                        onChanged: (newValue) {
                          setState(() {
                            height = newValue;
                          });
                        },
                      ),
                    ),
                  ],
                ),
              ),
            ),

            const SizedBox(height: 36),

            // 3) صف الوزن والعمر (WEIGHT / AGE) بنفس أبعاد الصورة
            Padding(
              padding: const EdgeInsets.symmetric(horizontal: 28),
              child: Row(
                children: [
                  Expanded(
                    child: SizedBox(
                      height: 135,
                      child: _CounterCard(
                        label: 'WEIGHT',
                        value: weight,
                        onMinus: () {
                          if (weight > 10) setState(() => weight--);
                        },
                        onPlus: () => setState(() => weight++),
                      ),
                    ),
                  ),
                  const SizedBox(width: 36),
                  Expanded(
                    child: SizedBox(
                      height: 135,
                      child: _CounterCard(
                        label: 'AGE',
                        value: age,
                        onMinus: () {
                          if (age > 1) setState(() => age--);
                        },
                        onPlus: () => setState(() => age++),
                      ),
                    ),
                  ),
                ],
              ),
            ),

            const Spacer(),

            // 4) زرار CALCULATE بنفس الارتفاع
            SizedBox(
              width: double.infinity,
              height: 64,
              child: ElevatedButton(
                style: ElevatedButton.styleFrom(
                  backgroundColor: const Color(0xFFFF0800),
                  foregroundColor: Colors.white,
                  shape: const RoundedRectangleBorder(
                    borderRadius: BorderRadius.zero,
                  ),
                ),
                onPressed: () {
                  final double heightInMeters = height / 100;
                  final double bmi = weight / (heightInMeters * heightInMeters);

                  Navigator.push(
                    context,
                    MaterialPageRoute(
                      builder: (context) => BmiResultScreen(bmi: bmi),
                    ),
                  );
                },
                child: const Text(
                  'CALCULATE',
                  style: TextStyle(
                    fontSize: 18,
                    fontWeight: FontWeight.bold,
                  ),
                ),
              ),
            ),
          ],
        ),
      ),
    );
  }
}

class _GenderCard extends StatelessWidget {
  const _GenderCard({
    required this.icon,
    required this.label,
    required this.isSelected,
    required this.onTap,
  });

  final IconData icon;
  final String label;
  final bool isSelected;
  final VoidCallback onTap;

  @override
  Widget build(BuildContext context) {
    return GestureDetector(
      onTap: onTap,
      child: Container(
        decoration: BoxDecoration(
          color: isSelected ? const Color(0xFF282C4B) : const Color(0xFF1D1E33),
          borderRadius: BorderRadius.circular(14),
          border: isSelected
              ? Border.all(color: const Color(0xFF5E17EB), width: 2)
              : null,
        ),
        child: Column(
          mainAxisAlignment: MainAxisAlignment.center,
          children: [
            Icon(icon, size: 54, color: Colors.white),
            const SizedBox(height: 10),
            Text(
              label,
              style: const TextStyle(
                color: Colors.white,
                fontSize: 16,
                fontWeight: FontWeight.bold,
              ),
            ),
          ],
        ),
      ),
    );
  }
}

class _CounterCard extends StatelessWidget {
  const _CounterCard({
    required this.label,
    required this.value,
    required this.onMinus,
    required this.onPlus,
  });

  final String label;
  final int value;
  final VoidCallback onMinus;
  final VoidCallback onPlus;

  @override
  Widget build(BuildContext context) {
    return Container(
      decoration: BoxDecoration(
        color: const Color(0xFF1D1E33),
        borderRadius: BorderRadius.circular(14),
      ),
      child: Column(
        mainAxisAlignment: MainAxisAlignment.center,
        children: [
          Text(
            label,
            style: const TextStyle(
              color: Colors.white,
              fontSize: 16,
              fontWeight: FontWeight.bold,
            ),
          ),
          const SizedBox(height: 6),
          Text(
            '$value',
            style: const TextStyle(
              color: Colors.white,
              fontSize: 26,
              fontWeight: FontWeight.bold,
            ),
          ),
          const SizedBox(height: 10),
          Row(
            mainAxisAlignment: MainAxisAlignment.center,
            children: [
              CircleAvatar(
                radius: 14,
                backgroundColor: const Color(0xFFDCDDE3),
                child: IconButton(
                  padding: EdgeInsets.zero,
                  icon: const Icon(
                    Icons.remove,
                    size: 18,
                    color: Color(0xFF1D1E33),
                  ),
                  onPressed: onMinus,
                ),
              ),
              const SizedBox(width: 14),
              CircleAvatar(
                radius: 14,
                backgroundColor: const Color(0xFFDCDDE3),
                child: IconButton(
                  padding: EdgeInsets.zero,
                  icon: const Icon(
                    Icons.add,
                    size: 18,
                    color: Color(0xFF1D1E33),
                  ),
                  onPressed: onPlus,
                ),
              ),
            ],
          ),
        ],
      ),
    );
  }
}
