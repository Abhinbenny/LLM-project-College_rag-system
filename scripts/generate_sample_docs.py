"""
Script to generate official-looking, realistic multi-page PDF documents
for the College Document Q&A RAG System:
1. Attendance Rules.pdf
2. MSc Data Science Syllabus.pdf
3. Exam Regulations.pdf
4. College Handbook.pdf
5. Placement Guidelines.pdf
"""

import os
from reportlab.lib.pagesizes import letter
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
    PageBreak,
    HRFlowable
)
from reportlab.pdfgen import canvas

class NumberedCanvas(canvas.Canvas):
    """Adds header, footer, and exact Page X of Y to every page."""
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._saved_page_states = []

    def showPage(self):
        self._saved_page_states.append(dict(self.__dict__))
        self._startPage()

    def save(self):
        num_pages = len(self._saved_page_states)
        for state in self._saved_page_states:
            self.__dict__.update(state)
            self.draw_page_decorations(num_pages)
            super().showPage()
        super().save()

    def draw_page_decorations(self, page_count):
        self.saveState()
        self.setFont("Helvetica-Bold", 8)
        self.setFillColor(colors.HexColor("#475569"))
        
        # Header (pages 2+)
        if self._pageNumber > 1:
            self.drawString(54, 11 * inch - 36, "APEX INSTITUTE OF SCIENCE & TECHNOLOGY — ACADEMIC POLICIES")
            self.setFont("Helvetica-Oblique", 8)
            self.drawRightString(8.5 * inch - 54, 11 * inch - 36, "OFFICIAL REGULATIONS")
            self.setStrokeColor(colors.HexColor("#cbd5e1"))
            self.setLineWidth(0.5)
            self.line(54, 11 * inch - 42, 8.5 * inch - 54, 11 * inch - 42)

        # Footer
        self.setFont("Helvetica", 8)
        self.drawString(54, 36, "Confidential & Academic Reference Only | Apex Institute")
        page_text = f"Page {self._pageNumber} of {page_count}"
        self.drawRightString(8.5 * inch - 54, 36, page_text)
        self.setStrokeColor(colors.HexColor("#cbd5e1"))
        self.setLineWidth(0.5)
        self.line(54, 46, 8.5 * inch - 54, 46)
        self.restoreState()


def build_pdf(filepath, title, subtitle, doc_code, sections_by_page):
    """Builds a formatted multi-page PDF."""
    doc = SimpleDocTemplate(
        filepath,
        pagesize=letter,
        leftMargin=54,
        rightMargin=54,
        topMargin=54,
        bottomMargin=54
    )
    
    styles = getSampleStyleSheet()
    
    title_style = ParagraphStyle(
        'DocTitle',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=20,
        leading=24,
        textColor=colors.HexColor("#1e293b"),
        spaceAfter=6
    )
    subtitle_style = ParagraphStyle(
        'DocSubtitle',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=11,
        leading=15,
        textColor=colors.HexColor("#4338ca"),
        spaceAfter=14
    )
    meta_style = ParagraphStyle(
        'MetaText',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=8,
        leading=11,
        textColor=colors.HexColor("#64748b")
    )
    h1_style = ParagraphStyle(
        'SectionH1',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=13,
        leading=17,
        textColor=colors.HexColor("#0f172a"),
        spaceBefore=12,
        spaceAfter=6
    )
    h2_style = ParagraphStyle(
        'SectionH2',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=10,
        leading=14,
        textColor=colors.HexColor("#334155"),
        spaceBefore=8,
        spaceAfter=4
    )
    body_style = ParagraphStyle(
        'BodyDark',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=9.5,
        leading=14,
        textColor=colors.HexColor("#1e293b"),
        spaceAfter=8
    )
    bullet_style = ParagraphStyle(
        'BulletDark',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=9.5,
        leading=14,
        textColor=colors.HexColor("#1e293b"),
        leftIndent=16,
        spaceAfter=4
    )
    callout_style = ParagraphStyle(
        'CalloutText',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=9,
        leading=13,
        textColor=colors.HexColor("#1e3a8a"),
        spaceAfter=4
    )

    story = []

    # Cover Header
    story.append(Paragraph(f"<b>APEX INSTITUTE OF SCIENCE AND TECHNOLOGY</b>", meta_style))
    story.append(Paragraph(f"Office of Academic Affairs & Administration | Document Code: <b>{doc_code}</b>", meta_style))
    story.append(Spacer(1, 10))
    story.append(Paragraph(title, title_style))
    story.append(Paragraph(subtitle, subtitle_style))
    story.append(HRFlowable(width="100%", thickness=1.5, color=colors.HexColor("#4338ca"), spaceBefore=2, spaceAfter=14))

    for page_idx, page_content in enumerate(sections_by_page):
        if page_idx > 0:
            story.append(PageBreak())
            story.append(Spacer(1, 10))
            story.append(Paragraph(f"<b>{title} (Continued)</b>", meta_style))
            story.append(HRFlowable(width="100%", thickness=0.8, color=colors.HexColor("#94a3b8"), spaceBefore=2, spaceAfter=12))

        for item in page_content:
            item_type = item[0]
            if item_type == 'h1':
                story.append(Paragraph(item[1], h1_style))
            elif item_type == 'h2':
                story.append(Paragraph(item[1], h2_style))
            elif item_type == 'p':
                story.append(Paragraph(item[1], body_style))
            elif item_type == 'bullet':
                story.append(Paragraph(f"• {item[1]}", bullet_style))
            elif item_type == 'callout':
                t = Table([[Paragraph(f"<b>IMPORTANT REGULATION:</b><br/>{item[1]}", callout_style)]], colWidths=[500])
                t.setStyle(TableStyle([
                    ('BACKGROUND', (0,0), (-1,-1), colors.HexColor("#eff6ff")),
                    ('BOX', (0,0), (-1,-1), 1, colors.HexColor("#93c5fd")),
                    ('PADDING', (0,0), (-1,-1), 8),
                ]))
                story.append(t)
                story.append(Spacer(1, 8))
            elif item_type == 'table':
                # item[1] is list of row lists
                table_data = [[Paragraph(cell, body_style) for cell in row] for row in item[1]]
                t = Table(table_data, colWidths=item[2] if len(item) > 2 else None)
                t.setStyle(TableStyle([
                    ('BACKGROUND', (0,0), (-1,0), colors.HexColor("#f1f5f9")),
                    ('BOTTOMPADDING', (0,0), (-1,-1), 5),
                    ('TOPPADDING', (0,0), (-1,-1), 5),
                    ('GRID', (0,0), (-1,-1), 0.5, colors.HexColor("#cbd5e1")),
                ]))
                story.append(t)
                story.append(Spacer(1, 8))
            elif item_type == 'space':
                story.append(Spacer(1, item[1]))

    doc.build(story, canvasmaker=NumberedCanvas)
    print(f"Generated: {filepath}")


def generate_all_sample_docs(output_dir):
    os.makedirs(output_dir, exist_ok=True)

    # 1. Attendance Rules.pdf
    build_pdf(
        os.path.join(output_dir, "Attendance Rules.pdf"),
        "Student Attendance Norms & Condonation Policy",
        "Mandatory Regulations Governing Course Attendance, Medical Exemption, and Detention",
        "AIST-REG-ATTN-2025",
        [
            # Page 1
            [
                ('h1', "1. Scope and Academic Applicability"),
                ('p', "These regulations govern all undergraduate (B.Tech, B.Sc) and postgraduate (M.Sc Data Science, M.Tech, MCA, MBA) degree programs at Apex Institute. Adherence to instructional hours is an indispensable component of the continuous academic evaluation process."),
                ('h1', "2. Minimum Mandatory Attendance Requirement"),
                ('p', "<b>2.1 Standard Attendance Requirement:</b> Every student enrolled in any course shall maintain a <b>minimum attendance of 75%</b> across all scheduled lecture sessions, tutorials, laboratory experiments, and seminars to become eligible to write the Semester End Examination (SEE)."),
                ('callout', "The minimum attendance requirement across all academic departments is strictly <b>75%</b>. Students with less than 75% attendance are ineligible to appear for the end-semester final exams unless condonation is officially granted."),
                ('p', "<b>2.2 Method of Computation:</b> Attendance percentage is calculated strictly as: <i>(Total Sessions Attended ÷ Total Scheduled Instructional Sessions) × 100</i>, calculated individually for each registered course code."),
                ('p', "<b>2.3 Grace Window:</b> Students are granted a maximum of 5 calendar days after the commencement of classes to settle registration adjustments without attendance penalties.")
            ],
            # Page 2
            [
                ('h1', "3. Condonation of Attendance Shortage (Medical & Extraordinary Grounds)"),
                ('p', "<b>3.1 Eligibility Range for Condonation:</b> Students whose overall course attendance falls between <b>65.0% and 74.9%</b> may submit a formal petition for attendance condonation to the Office of the Dean of Academic Affairs."),
                ('bullet', "Condonation is granted strictly for serious prolonged hospitalization, contagious diseases, surgical procedures, or bereavement in the immediate family."),
                ('bullet', "University-sanctioned representation in national or state sports tournaments, hackathons, or academic conferences qualifies for duty-leave condonation."),
                ('p', "<b>3.2 Prescribed Condonation Processing Fee:</b> An administrative condonation processing fee of <b>₹1,500 per semester</b> must be remitted at the University Accounts Counter following committee approval."),
                ('p', "<b>3.3 Submission Deadline & Medical Documentation:</b> The medical certificate signed by a Registered Medical Practitioner (minimum MBBS rank or Civil Surgeon) must be submitted within <b>7 working days</b> of the student resuming classes."),
                ('h1', "4. Strict Detention Norms (Below 65% Attendance)"),
                ('p', "<b>4.1 Zero-Tolerance Threshold:</b> Any student securing <b>less than 65% attendance</b> in any course code shall NOT be eligible for condonation under any circumstances."),
                ('p', "<b>4.2 Academic Penalty (Grade 'FA'):</b> Students detained under this clause will receive an official grade of <b>'FA' (Failure due to Attendance)</b> on their transcripts, will be debarred from the Semester End Examination, and must re-register and re-attend the entire course during the subsequent academic year.")
            ],
            # Page 3
            [
                ('h1', "5. Automated Attendance Logging and Redressal Protocol"),
                ('p', "<b>5.1 Biometric & Smart-Card Logging:</b> Classroom attendance is recorded via RFID smart-cards or biometric terminals within the first 10 minutes of scheduled lecture hours. Late arrivals exceeding 10 minutes will be recorded as absent."),
                ('p', "<b>5.2 Discrepancy Resolution Window:</b> Any discrepancy in attendance records must be reported to the respective Course Instructor and Department Academic Coordinator within <b>48 hours</b> of log publication on the Student ERP Portal."),
                ('h2', "Summary of Attendance Categories and Actions"),
                ('table', [
                    ["Attendance Bracket", "Status", "Applicable Action / Penalty"],
                    ["75% – 100%", "Eligible", "Direct clearance for Semester End Examination (SEE)"],
                    ["65% – 74.9%", "Conditionally Eligible", "Subject to Dean approval + ₹1,500 fine + Medical Certificate"],
                    ["Below 65%", "Detained (FA Grade)", "Debarred from SEE; mandatory repeat and re-registration next year"]
                ], [120, 140, 240]),
                ('space', 10),
                ('p', "<i>Approved by the Academic Council. Violations and forged medical certificates will result in disciplinary debarment.</i>")
            ]
        ]
    )

    # 2. MSc Data Science Syllabus.pdf
    build_pdf(
        os.path.join(output_dir, "MSc Data Science Syllabus.pdf"),
        "M.Sc. Data Science Curriculum & Course Syllabus",
        "Two-Year Full-Time Post-Graduate Degree Program Structure & Course Credits",
        "AIST-SYL-MDS-2025",
        [
            # Page 1
            [
                ('h1', "1. Program Overview and Academic Objectives"),
                ('p', "The Master of Science in Data Science (M.Sc. DS) is an intensive 2-year post-graduate program comprising 4 semesters, designed to equip graduates with rigorous competencies in statistical modeling, machine learning, distributed computing, and large language models (LLMs)."),
                ('h1', "2. Admission Eligibility and Credit Architecture"),
                ('bullet', "<b>Eligibility:</b> Bachelor's degree (B.Sc / B.Tech / B.E / BCA) with Mathematics, Statistics, or Computer Science, with a minimum cumulative score of <b>55%</b> (50% for reserved categories)."),
                ('bullet', "<b>Total Degree Credits:</b> <b>88 Academic Credits</b> distributed across 4 semesters (Semester 1: 22, Semester 2: 22, Semester 3: 24, Semester 4: 20 credits)."),
                ('h1', "3. Semester 1 Core Course Curriculum"),
                ('table', [
                    ["Course Code", "Course Title", "Credits", "Type"],
                    ["MDS-101", "Mathematical & Statistical Foundations of Data Science", "4", "Core Lecture"],
                    ["MDS-102", "Advanced Python & Algorithmic Problem Solving", "4", "Core Lecture"],
                    ["MDS-103", "Relational Databases, NoSQL & Distributed Storage", "3", "Core Lecture"],
                    ["MDS-104", "Applied Machine Learning & Pattern Recognition", "4", "Core Lecture"],
                    ["MDS-105", "Data Science Engineering Lab I (NumPy, Pandas, Scikit)", "3", "Laboratory"],
                    ["MDS-106", "Professional Ethics & Technical Communication", "2", "Seminar"],
                    ["Total", "Semester 1 Cumulative Credits", "22", ""]
                ], [80, 260, 60, 100])
            ],
            # Page 2
            [
                ('h1', "4. Semester 2 Core Course Curriculum"),
                ('table', [
                    ["Course Code", "Course Title", "Credits", "Type"],
                    ["MDS-201", "Deep Learning & Artificial Neural Networks (PyTorch)", "4", "Core Lecture"],
                    ["MDS-202", "Big Data Engineering with Apache Spark & Kafka", "4", "Core Lecture"],
                    ["MDS-203", "Natural Language Processing & Generative AI / LLMs", "4", "Core Lecture"],
                    ["MDS-204", "Elective I: Computer Vision / Reinforcement Learning", "3", "Elective"],
                    ["MDS-205", "Deep Learning & MLOps Laboratory (Docker, FastEmbed)", "3", "Laboratory"],
                    ["MDS-206", "Minor Research Project & Technical Paper Writing", "4", "Project"],
                    ["Total", "Semester 2 Cumulative Credits", "22", ""]
                ], [80, 260, 60, 100]),
                ('h1', "5. Key Syllabus Detail: MDS-203 Natural Language Processing & LLMs"),
                ('p', "<b>Unit I: Text Preprocessing & Embeddings:</b> Tokenization, BPE, Word2Vec, FastText, BERT embeddings, Sentence Transformers, and vector spaces."),
                ('p', "<b>Unit II: Attention Mechanisms & Transformers:</b> Scaled Dot-Product Attention, Multi-Head Attention, Encoder-Decoder architectures, Positional Encodings."),
                ('p', "<b>Unit III: Retrieval-Augmented Generation (RAG):</b> Vector databases (FAISS, ChromaDB), chunking strategies, dense retrieval, re-ranking, source citation mechanisms, Hallucination prevention."),
                ('p', "<b>Unit IV: Fine-Tuning & Quantization:</b> LoRA, QLoRA, GGUF models, prompt engineering, and Ollama/vLLM inference optimization.")
            ],
            # Page 3
            [
                ('h1', "6. Semester 3 & 4: Capstone Industry Internship"),
                ('p', "<b>Semester 3:</b> Advanced Specialized Electives (Cloud Data Warehousing, Time-Series Analysis, Graph Neural Networks) and Comprehensive Capstone Phase I (Total: 24 credits)."),
                ('p', "<b>Semester 4:</b> <b>Mandatory 6-Month Full-Time Industry Internship / Dissertation (20 Credits)</b>. Every candidate must complete an approved industry internship and publish at least one peer-reviewed research paper in a Scopus-indexed conference or journal prior to degree conferment."),
                ('h2', "Laboratory Infrastructure & Compute Access"),
                ('p', "M.Sc Data Science scholars receive dedicated compute allocations on the Apex GPU Supercluster (NVIDIA H100 / A100 nodes) for deep neural training and LLM evaluation tasks."),
                ('callout', "Passing grade requirement: Students must secure a minimum of 40% in each individual theory examination and 50% in laboratory practical assessments to be awarded credit.")
            ]
        ]
    )

    # 3. Exam Regulations.pdf
    build_pdf(
        os.path.join(output_dir, "Exam Regulations.pdf"),
        "Examination Regulations & Grading System",
        "Rules Governing Internal Assessment, Semester Examinations, Grading Scale, and Revaluation",
        "AIST-REG-EXAM-2025",
        [
            # Page 1
            [
                ('h1', "1. Examination Structure and Weightage Distribution"),
                ('p', "All degree programs operate under the Choice Based Credit System (CBCS). Course assessment is divided into two distinct components:"),
                ('bullet', "<b>Continuous Internal Evaluation (CIE):</b> Weighs <b>40% (40 Marks)</b>. Comprises two Mid-Semester Tests (20 marks), Quizzes & Course Assignments (10 marks), and Mini-Projects/Seminars (10 marks)."),
                ('bullet', "<b>Semester End Examination (SEE):</b> Weighs <b>60% (60 Marks)</b>. A comprehensive 3-hour theoretical examination covering the entire prescribed course syllabus."),
                ('h1', "2. Passing Criteria and Minimum Score Thresholds"),
                ('p', "To secure a passing grade in any theory or practical course, a candidate must satisfy both of the following mandatory conditions:"),
                ('callout', "<b>MANDATORY PASS CRITERIA:</b><br/>1. Minimum <b>40% marks in the Semester End Examination (SEE)</b>, i.e., at least 24 out of 60 marks.<br/>2. Minimum <b>40% in aggregate (CIE + SEE)</b>, i.e., at least 40 out of 100 total marks."),
                ('p', "Failure to attain 24 marks in the SEE examination will result in an automatic 'F' (Fail) grade, regardless of how high the internal CIE score may be.")
            ],
            # Page 2
            [
                ('h1', "3. 10-Point Relative Grading System"),
                ('table', [
                    ["Letter Grade", "Grade Points", "Marks Percentage Range", "Performance Description"],
                    ["O", "10.0", "90% – 100%", "Outstanding"],
                    ["A+", "9.0", "80% – 89.9%", "Excellent"],
                    ["A", "8.0", "70% – 79.9%", "Very Good"],
                    ["B+", "7.0", "60% – 69.9%", "Good"],
                    ["B", "6.0", "55% – 59.9%", "Above Average"],
                    ["C", "5.0", "50% – 54.9%", "Average"],
                    ["P", "4.0", "40% – 49.9%", "Pass"],
                    ["F", "0.0", "Below 40%", "Fail (Must appear for Supplementary)"],
                    ["FA", "0.0", "–", "Detained due to Attendance Shortage"]
                ], [80, 80, 140, 200]),
                ('h1', "4. Computation of SGPA and CGPA"),
                ('p', "<b>Semester Grade Point Average (SGPA):</b> Σ(Course Credits × Grade Points) ÷ Σ(Course Credits for the Semester)."),
                ('p', "<b>Cumulative Grade Point Average (CGPA):</b> Calculated across all cumulative credits earned across all completed semesters.")
            ],
            # Page 3
            [
                ('h1', "5. Supplementary Examinations and Revaluation Protocol"),
                ('p', "<b>5.1 Revaluation Application:</b> Students dissatisfied with their evaluation may apply for answer-script photocopy and revaluation within <b>15 calendar days</b> from the publication of results on the ERP portal. The revaluation fee is <b>₹1,000 per paper</b>."),
                ('p', "<b>5.2 Supplementary Examination Schedule:</b> Supplementary examinations for odd and even semesters are conducted within <b>30 working days</b> following even semester results announcement."),
                ('h1', "6. Academic Malpractice and Examination Code of Conduct"),
                ('p', "Possession of mobile phones, smartwatches, cheat sheets, or unauthorized electronic gadgets inside the examination hall is strictly prohibited."),
                ('bullet', "<b>First Offense:</b> Immediate cancellation of the current paper and award of 'F' grade."),
                ('bullet', "<b>Second Offense / Organized Malpractice:</b> Rustication and debarment from all university examinations for a minimum period of <b>2 consecutive semesters</b>.")
            ]
        ]
    )

    # 4. College Handbook.pdf
    build_pdf(
        os.path.join(output_dir, "College Handbook.pdf"),
        "Student Campus Handbook & General Regulations",
        "Campus Facilities, Code of Conduct, Library Rules, and Student Support Services",
        "AIST-HDBK-GEN-2025",
        [
            # Page 1
            [
                ('h1', "1. Welcome to Apex Institute of Science & Technology"),
                ('p', "Apex Institute is an autonomous institution accredited with <b>NAAC 'A++' Grade</b> and ranked among premier engineering and research institutions. This handbook provides essential guidance regarding institutional policies, student welfare, and campus etiquette."),
                ('h1', "2. Anti-Ragging Policy & Zero-Tolerance Directive"),
                ('p', "Ragging in any form—physical, verbal, psychological, or digital—is strictly prohibited under University Grants Commission (UGC) regulations and punishable by immediate expulsion and criminal proceedings."),
                ('callout', "<b>ANTI-RAGGING 24x7 TOLL-FREE HELPLINE:</b><br/>National Helpline: 1800-180-5522 | Campus Flying Squad: +91-98765-43210<br/>Direct Email: antiragging@apex.edu.in"),
                ('h1', "3. Mandatory Campus Identity Card Policy"),
                ('p', "Every registered student must wear their RFID Smart Identity Card visibly at all times inside campus premises. A penalty fee of <b>₹500</b> is levied for issuing a replacement smart card in case of loss or damage.")
            ],
            # Page 2
            [
                ('h1', "4. Central Library Rules & Facilities"),
                ('p', "The Central Library is an automated learning resource center containing over 120,000 volumes, IEEE Xplore, ACM Digital Library, and Springer online subscriptions."),
                ('bullet', "<b>Operating Hours:</b> Monday to Saturday: <b>8:00 AM to 10:00 PM</b>; Sundays & Exam Weeks: <b>9:00 AM to Midnight (12:00 AM)</b>."),
                ('bullet', "<b>Borrowing Entitlements:</b> PG students (including M.Sc Data Science) may borrow up to <b>6 books simultaneously for a duration of 14 calendar days</b>."),
                ('bullet', "<b>Overdue Fines:</b> An overdue fine of <b>₹5 per book per day</b> is charged after the 14-day borrowing duration."),
                ('h1', "5. Healthcare and 24x7 Emergency Services"),
                ('p', "The Campus Health Center is staffed with two resident medical officers and 24-hour nursing personnel. Emergency ambulance transit to the Apollo Multispeciality Hospital is provided free of cost for registered students.")
            ],
            # Page 3
            [
                ('h1', "6. Hostel Residence Norms and Curfew Timings"),
                ('p', "Hostel residents must adhere strictly to the general curfew timing:"),
                ('bullet', "<b>General In-Campus Curfew:</b> All students must swipe into their designated hostel blocks before <b>9:30 PM</b>."),
                ('bullet', "<b>Late Entry Passes:</b> Up to 3 late entries per calendar month until 10:30 PM are permitted strictly with prior digital approval from the Chief Hostel Warden via the ERP app."),
                ('bullet', "<b>Visitor Restrictions:</b> Day-scholars and outside visitors are prohibited inside hostel residential rooms after 7:00 PM."),
                ('h1', "7. Student Grievance Redressal Committee (SGRC)"),
                ('p', "The SGRC convenes bi-weekly to address complaints regarding academic fairness, cafeteria hygiene, hostel infrastructure, and administrative delays. Appeals can be lodged confidentially via studentportal.apex.edu.in/grievance.")
            ]
        ]
    )

    # 5. Placement Guidelines.pdf
    build_pdf(
        os.path.join(output_dir, "Placement Guidelines.pdf"),
        "Campus Recruitment & Corporate Placement Guidelines",
        "Corporate Relations, Eligibility Thresholds, One-Offer Policy, and Code of Professional Conduct",
        "AIST-TPO-GUIDE-2025",
        [
            # Page 1
            [
                ('h1', "1. Corporate Relations and Placement Overview"),
                ('p', "The Training and Placement Cell (T&P Cell) facilitates campus recruitment opportunities for graduating undergraduate and postgraduate cohorts including M.Sc Data Science, B.Tech, and MCA candidates."),
                ('h1', "2. General Eligibility Criteria for Placement Drives"),
                ('p', "Students wishing to participate in on-campus recruitment drives must fulfill the following mandatory qualifications:"),
                ('bullet', "<b>Minimum Academic Threshold:</b> A minimum cumulative <b>CGPA of 7.00</b> (or equivalent 70%) aggregate across all completed semesters at the time of company registration."),
                ('bullet', "<b>Active Backlogs Policy:</b> Candidates must have <b>ZERO active backlogs</b>. All previous semester subjects must be cleared prior to registering for any recruitment process."),
                ('bullet', "<b>T&P Training Attendance:</b> Mandatory minimum <b>80% attendance</b> in corporate readiness workshops, mock coding interviews, and verbal aptitude sessions organized by the placement department."),
                ('callout', "Candidates with a CGPA below 7.00 or with active backlogs will not be shortlisted on the corporate hiring portal.")
            ],
            # Page 2
            [
                ('h1', "3. Corporate Tiers and Compensation Brackets"),
                ('table', [
                    ["Placement Category", "CTC Compensation Bracket", "Recruiter Examples"],
                    ["Tier 1: Dream Super", "CTC ≥ ₹14.00 Lakhs Per Annum (LPA)", "Google, Microsoft, Amazon, Nvidia, Goldman Sachs"],
                    ["Tier 2: Product Core", "CTC between ₹8.00 LPA and ₹13.99 LPA", "Oracle, SAP, Cisco, Deloitte, Fractal Analytics"],
                    ["Tier 3: Service / Mass", "CTC < ₹8.00 LPA", "TCS Digital, Infosys, Cognizant, Wipro, Capgemini"]
                ], [120, 180, 200]),
                ('h1', "4. Institutional 'One-Offer' Policy & Upgrade Norms"),
                ('p', "To ensure equitable distribution of career opportunities among all graduating students, the university enforces a strict <b>One-Offer Regulation</b>:"),
                ('bullet', "<b>Securing a Tier 3 Offer:</b> A student who secures an offer in Tier 3 (< ₹8 LPA) remains eligible to compete for Tier 2 and Tier 1 opportunities."),
                ('bullet', "<b>Securing a Tier 2 Offer:</b> A student who secures an offer in Tier 2 remains eligible to apply exclusively for <b>Tier 1 (Dream) companies</b>."),
                ('bullet', "<b>Securing a Tier 1 Dream Offer:</b> Upon receiving an offer in Tier 1 (CTC ≥ ₹14 LPA), the candidate is considered <b>Placed Out</b> and is immediately de-registered from all further campus placement processes.")
            ],
            # Page 3
            [
                ('h1', "5. Professional Code of Conduct and Disciplinary Debarment"),
                ('p', "<b>5.1 Dress Code:</b> Formal business attire (Western dark suit or formal trousers with collared shirt and tie, formal leather shoes) is strictly mandatory for all recruitment rounds."),
                ('p', "<b>5.2 Rejection After Acceptance:</b> Any student who formally accepts a campus offer and subsequently backs out without written approval from the T&P Director will face:"),
                ('bullet', "Cancellation of institutional recommendation letters (LOR) for higher studies."),
                ('bullet', "Suspension of degree transcript dispatch for a mandatory period of 6 months."),
                ('bullet', "Permanent blacklisting from alumni referral networks."),
                ('p', "<b>5.3 PPO (Pre-Placement Offer) Policy:</b> Any student receiving a Pre-Placement Offer (PPO) during their summer or 6-month industry internship must communicate the offer to the T&P Cell within 72 hours.")
            ]
        ]
    )

    print("All 5 College Sample Documents generated successfully!")

if __name__ == "__main__":
    out_path = r"C:\Users\abhin\.gemini\antigravity-ide\scratch\college_rag_app\data\sample_documents"
    generate_all_sample_docs(out_path)
