import 'package:flutter/material.dart';

void main() {
  runApp(const EditProfileScreen());
}

class EditProfileScreen extends StatefulWidget {
  const EditProfileScreen({super.key});

  @override
  State<EditProfileScreen> createState() => _EditProfileScreenState();
}

class _EditProfileScreenState extends State<EditProfileScreen> {
  final TextEditingController _firstNameController =
      TextEditingController(text: 'Sabrina');
  final TextEditingController _lastNameController =
      TextEditingController(text: 'Aryan');
  final TextEditingController _usernameController =
      TextEditingController(text: '@Sabrina');
  final TextEditingController _emailController =
      TextEditingController(text: '@SabrinaAry208@gmailcom');
  final TextEditingController _phoneController =
      TextEditingController(text: '904 6470');

  String _selectedCountryCode = '+234';
  String? _selectedBirthDate;
  String? _selectedGender;

  static const List<String> _countryCodes = ['+234', '+20', '+966', '+1'];
  static const List<String> _genders = ['Female', 'Male', 'Other'];

  @override
  void dispose() {
    _firstNameController.dispose();
    _lastNameController.dispose();
    _usernameController.dispose();
    _emailController.dispose();
    _phoneController.dispose();
    super.dispose();
  }

  Future<void> _pickBirthDate(BuildContext context) async {
    final DateTime? picked = await showDatePicker(
      context: context,
      initialDate: DateTime(2000, 1, 1),
      firstDate: DateTime(1920),
      lastDate: DateTime.now(),
    );
    if (picked != null) {
      setState(() {
        _selectedBirthDate =
            '${picked.day.toString().padLeft(2, '0')}/${picked.month.toString().padLeft(2, '0')}/${picked.year}';
      });
    }
  }

  @override
  Widget build(BuildContext context) {
    return MaterialApp(
      debugShowCheckedModeBanner: false,
      home: Scaffold(
        backgroundColor: const Color(0xFFE7E2E3),
        body: SafeArea(
          child: Column(
            children: [
              // Top header container with gradient, curved shape, and back button Row
              Container(
                height: 140,
                width: double.infinity,
                decoration: const BoxDecoration(
                  gradient: LinearGradient(
                    begin: Alignment.topCenter,
                    end: Alignment.bottomCenter,
                    colors: [
                      Color(0xFF7B4A4A),
                      Color(0xFFA48989),
                      Color(0xFFE7E2E3),
                    ],
                  ),
                ),
                child: Stack(
                  children: [
                    Positioned.fill(
                      child: CustomPaint(
                        painter: _HeaderShapePainter(),
                      ),
                    ),
                    Padding(
                      padding: const EdgeInsets.symmetric(
                        horizontal: 20,
                        vertical: 18,
                      ),
                      child: Row(
                        children: [
                          Container(
                            width: 30,
                            height: 36,
                            decoration: BoxDecoration(
                              color: Colors.white.withValues(alpha: 0.18),
                              borderRadius: BorderRadius.circular(8),
                            ),
                            child: IconButton(
                              padding: EdgeInsets.zero,
                              icon: const Icon(
                                Icons.arrow_back_ios_new,
                                color: Colors.white,
                                size: 16,
                              ),
                              onPressed: () {},
                            ),
                          ),
                        ],
                      ),
                    ),
                  ],
                ),
              ),

              // Main white body inside Expanded
              Expanded(
                child: Container(
                  width: double.infinity,
                  decoration: const BoxDecoration(
                    color: Colors.white,
                    borderRadius: BorderRadius.only(
                      topLeft: Radius.circular(32),
                      topRight: Radius.circular(32),
                    ),
                  ),
                  child: Stack(
                    clipBehavior: Clip.none,
                    children: [
                      Padding(
                        padding: const EdgeInsets.only(top: 62),
                        child: SingleChildScrollView(
                          padding: const EdgeInsets.fromLTRB(32, 8, 32, 24),
                          child: Column(
                            crossAxisAlignment: CrossAxisAlignment.start,
                            children: [
                              const Text(
                                'Edit Profile',
                                style: TextStyle(
                                  fontSize: 25,
                                  fontWeight: FontWeight.w600,
                                  color: Colors.black,
                                ),
                              ),
                              const SizedBox(height: 18),
                              _LabeledTextField(
                                label: 'First Name',
                                controller: _firstNameController,
                              ),
                              const SizedBox(height: 12),
                              _LabeledTextField(
                                label: 'Last Name',
                                controller: _lastNameController,
                              ),
                              const SizedBox(height: 12),
                              _LabeledTextField(
                                label: 'Username',
                                controller: _usernameController,
                              ),
                              const SizedBox(height: 12),
                              _LabeledTextField(
                                label: 'Email',
                                controller: _emailController,
                                keyboardType: TextInputType.emailAddress,
                              ),
                              const SizedBox(height: 12),
                              const Text(
                                'Phone Number',
                                style: TextStyle(
                                  fontSize: 12,
                                  color: Color(0xFF8A8A8A),
                                ),
                              ),
                              const SizedBox(height: 4),
                              Container(
                                height: 42,
                                padding: const EdgeInsets.symmetric(
                                  horizontal: 12,
                                ),
                                decoration: BoxDecoration(
                                  color: Colors.white,
                                  borderRadius: BorderRadius.circular(10),
                                  border: Border.all(
                                    color: Colors.black87,
                                    width: 1.1,
                                  ),
                                ),
                                child: Row(
                                  children: [
                                    DropdownButtonHideUnderline(
                                      child: DropdownButton<String>(
                                        value: _selectedCountryCode,
                                        icon: const Icon(
                                          Icons.arrow_drop_down,
                                          color: Colors.black,
                                          size: 20,
                                        ),
                                        style: const TextStyle(
                                          fontSize: 13.5,
                                          color: Color(0xFF7A7A7A),
                                        ),
                                        items: _countryCodes
                                            .map(
                                              (code) => DropdownMenuItem(
                                                value: code,
                                                child: Text(code),
                                              ),
                                            )
                                            .toList(),
                                        onChanged: (value) {
                                          if (value != null) {
                                            setState(() {
                                              _selectedCountryCode = value;
                                            });
                                          }
                                        },
                                      ),
                                    ),
                                    const SizedBox(width: 6),
                                    Expanded(
                                      child: TextField(
                                        controller: _phoneController,
                                        keyboardType: TextInputType.phone,
                                        cursorColor: const Color(0xFF56C596),
                                        style: const TextStyle(
                                          fontSize: 14,
                                          color: Colors.black,
                                          fontWeight: FontWeight.w500,
                                        ),
                                        decoration: const InputDecoration(
                                          border: InputBorder.none,
                                          isDense: true,
                                          contentPadding: EdgeInsets.zero,
                                        ),
                                      ),
                                    ),
                                  ],
                                ),
                              ),
                              const SizedBox(height: 18),
                              Builder(
                                builder: (innerContext) => InkWell(
                                  borderRadius: BorderRadius.circular(10),
                                  onTap: () => _pickBirthDate(innerContext),
                                  child: Container(
                                    height: 42,
                                    padding: const EdgeInsets.symmetric(
                                      horizontal: 14,
                                    ),
                                    decoration: BoxDecoration(
                                      color: Colors.white,
                                      borderRadius: BorderRadius.circular(10),
                                      border: Border.all(
                                        color: Colors.black87,
                                        width: 1.1,
                                      ),
                                    ),
                                    child: Row(
                                      mainAxisAlignment:
                                          MainAxisAlignment.spaceBetween,
                                      children: [
                                        Text(
                                          _selectedBirthDate ?? 'Birth',
                                          style: TextStyle(
                                            fontSize: 13.5,
                                            color: _selectedBirthDate == null
                                                ? const Color(0xFF8A8A8A)
                                                : Colors.black,
                                          ),
                                        ),
                                        const Icon(
                                          Icons.arrow_drop_down,
                                          color: Colors.black,
                                        ),
                                      ],
                                    ),
                                  ),
                                ),
                              ),
                              const SizedBox(height: 10),
                              Container(
                                height: 42,
                                padding: const EdgeInsets.symmetric(
                                  horizontal: 14,
                                ),
                                decoration: BoxDecoration(
                                  color: Colors.white,
                                  borderRadius: BorderRadius.circular(10),
                                  border: Border.all(
                                    color: Colors.black87,
                                    width: 1.1,
                                  ),
                                ),
                                child: Row(
                                  children: [
                                    Expanded(
                                      child: DropdownButtonHideUnderline(
                                        child: DropdownButton<String>(
                                          isExpanded: true,
                                          value: _selectedGender,
                                          hint: const Text(
                                            'Gender',
                                            style: TextStyle(
                                              fontSize: 13.5,
                                              color: Color(0xFF8A8A8A),
                                            ),
                                          ),
                                          icon: const Icon(
                                            Icons.arrow_drop_down,
                                            color: Colors.black,
                                          ),
                                          style: const TextStyle(
                                            fontSize: 13.5,
                                            color: Colors.black,
                                          ),
                                          items: _genders
                                              .map(
                                                (gender) => DropdownMenuItem(
                                                  value: gender,
                                                  child: Text(gender),
                                                ),
                                              )
                                              .toList(),
                                          onChanged: (value) {
                                            setState(() {
                                              _selectedGender = value;
                                            });
                                          },
                                        ),
                                      ),
                                    ),
                                  ],
                                ),
                              ),
                              const SizedBox(height: 28),
                              Center(
                                child: ClipRRect(
                                  borderRadius: BorderRadius.circular(24),
                                  child: Material(
                                    color: const Color(0xFF0E4B7E),
                                    child: InkWell(
                                      onTap: () {},
                                      child: SizedBox(
                                        width: 245,
                                        height: 44,
                                        child: Stack(
                                          children: [
                                            Positioned.fill(
                                              child: CustomPaint(
                                                painter:
                                                    _ButtonWaveLinesPainter(),
                                              ),
                                            ),
                                            const Center(
                                              child: Row(
                                                mainAxisSize: MainAxisSize.min,
                                                children: [
                                                  Text(
                                                    'Change Password',
                                                    style: TextStyle(
                                                      color: Colors.white,
                                                      fontSize: 13.5,
                                                      fontWeight:
                                                          FontWeight.w600,
                                                    ),
                                                  ),
                                                  SizedBox(width: 10),
                                                  Icon(
                                                    Icons.lock,
                                                    color: Colors.white,
                                                    size: 16,
                                                  ),
                                                ],
                                              ),
                                            ),
                                          ],
                                        ),
                                      ),
                                    ),
                                  ),
                                ),
                              ),
                            ],
                          ),
                        ),
                      ),

                      // Profile Avatar overlapping the header and white container
                      Positioned(
                        top: -54,
                        left: 0,
                        right: 0,
                        child: Center(
                          child: SizedBox(
                            width: 106,
                            height: 106,
                            child: Stack(
                              clipBehavior: Clip.none,
                              children: [
                                ClipOval(
                                  child: Container(
                                    width: 102,
                                    height: 102,
                                    color: const Color(0xFFD9CFCB),
                                    child: Image.network(
                                      'https://images.unsplash.com/photo-1531746020798-e6953c6e8e04?w=400',
                                      fit: BoxFit.cover,
                                      errorBuilder:
                                          (context, error, stackTrace) {
                                        return const Icon(
                                          Icons.person,
                                          size: 56,
                                          color: Colors.white,
                                        );
                                      },
                                    ),
                                  ),
                                ),
                                Positioned(
                                  right: 0,
                                  bottom: 2,
                                  child: Container(
                                    width: 28,
                                    height: 28,
                                    decoration: const BoxDecoration(
                                      color: Color(0xFF0E4B7E),
                                      shape: BoxShape.circle,
                                    ),
                                    child: const Icon(
                                      Icons.edit,
                                      color: Colors.white,
                                      size: 14,
                                    ),
                                  ),
                                ),
                              ],
                            ),
                          ),
                        ),
                      ),
                    ],
                  ),
                ),
              ),
            ],
          ),
        ),
      ),
    );
  }
}

class _LabeledTextField extends StatelessWidget {
  const _LabeledTextField({
    required this.label,
    required this.controller,
    this.keyboardType,
  });

  final String label;
  final TextEditingController controller;
  final TextInputType? keyboardType;

  @override
  Widget build(BuildContext context) {
    return Column(
      crossAxisAlignment: CrossAxisAlignment.start,
      children: [
        Text(
          label,
          style: const TextStyle(
            fontSize: 12,
            color: Color(0xFF8A8A8A),
          ),
        ),
        const SizedBox(height: 4),
        SizedBox(
          height: 42,
          child: TextField(
            controller: controller,
            keyboardType: keyboardType,
            style: const TextStyle(
              fontSize: 13.5,
              color: Colors.black,
              fontWeight: FontWeight.w500,
            ),
            decoration: InputDecoration(
              filled: true,
              fillColor: Colors.white,
              contentPadding: const EdgeInsets.symmetric(
                horizontal: 14,
                vertical: 10,
              ),
              enabledBorder: OutlineInputBorder(
                borderRadius: BorderRadius.circular(10),
                borderSide: const BorderSide(
                  color: Colors.black87,
                  width: 1.1,
                ),
              ),
              focusedBorder: OutlineInputBorder(
                borderRadius: BorderRadius.circular(10),
                borderSide: const BorderSide(
                  color: Color(0xFF0E4B7E),
                  width: 1.4,
                ),
              ),
            ),
          ),
        ),
      ],
    );
  }
}

class _HeaderShapePainter extends CustomPainter {
  @override
  void paint(Canvas canvas, Size size) {
    final Path path = Path()
      ..moveTo(size.width * 0.62, 0)
      ..cubicTo(
        size.width * 0.52,
        size.height * 0.25,
        size.width * 0.78,
        size.height * 0.35,
        size.width * 0.74,
        size.height * 0.72,
      )
      ..cubicTo(
        size.width * 0.72,
        size.height * 0.92,
        size.width * 0.85,
        size.height,
        size.width,
        size.height,
      )
      ..lineTo(size.width, 0)
      ..close();

    final Paint fillPaint = Paint()
      ..shader = const LinearGradient(
        begin: Alignment.topCenter,
        end: Alignment.bottomCenter,
        colors: [
          Color(0xFF473748),
          Color(0xFF9F96A2),
          Color(0xFFE7E2E3),
        ],
      ).createShader(Rect.fromLTWH(0, 0, size.width, size.height));

    canvas.drawPath(path, fillPaint);

    final Paint strokePaint = Paint()
      ..color = const Color(0xFF3E3440)
      ..style = PaintingStyle.stroke
      ..strokeWidth = 1.0;

    final Path borderPath = Path()
      ..moveTo(size.width * 0.62, 0)
      ..cubicTo(
        size.width * 0.52,
        size.height * 0.25,
        size.width * 0.78,
        size.height * 0.35,
        size.width * 0.74,
        size.height * 0.72,
      )
      ..cubicTo(
        size.width * 0.72,
        size.height * 0.92,
        size.width * 0.85,
        size.height,
        size.width,
        size.height,
      );

    canvas.drawPath(borderPath, strokePaint);
  }

  @override
  bool shouldRepaint(covariant CustomPainter oldDelegate) => false;
}

class _ButtonWaveLinesPainter extends CustomPainter {
  @override
  void paint(Canvas canvas, Size size) {
    final Paint paint = Paint()
      ..color = Colors.white.withValues(alpha: 0.85)
      ..style = PaintingStyle.stroke
      ..strokeWidth = 1.6
      ..strokeCap = StrokeCap.round;

    final Path line1 = Path()
      ..moveTo(size.width * 0.87, 0)
      ..quadraticBezierTo(
        size.width * 0.84,
        size.height * 0.35,
        size.width * 0.78,
        size.height * 0.38,
      );

    final Path line2 = Path()
      ..moveTo(size.width * 0.82, size.height * 0.52)
      ..quadraticBezierTo(
        size.width * 0.89,
        size.height * 0.78,
        size.width * 0.91,
        size.height,
      );

    final Path line3 = Path()
      ..moveTo(size.width * 0.98, size.height * 0.45)
      ..quadraticBezierTo(
        size.width * 0.94,
        size.height * 0.72,
        size.width * 0.95,
        size.height,
      );

    canvas.drawPath(line1, paint);
    canvas.drawPath(line2, paint);
    canvas.drawPath(line3, paint);
  }

  @override
  bool shouldRepaint(covariant CustomPainter oldDelegate) => false;
}
