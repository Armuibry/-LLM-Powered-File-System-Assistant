#!/usr/bin/env python3
"""
generate_resumes.py — Generate 10 dummy resume files (PDF, DOCX, TXT) in the resumes/ directory.

Run once to populate sample data:
    python generate_resumes.py
"""

from pathlib import Path

from docx import Document
from reportlab.lib.pagesizes import LETTER
from reportlab.lib.units import inch
from reportlab.pdfgen import canvas

RESUMES_DIR = Path(__file__).parent / "resumes"

CANDIDATES = [
    {
        "name": "John Doe",
        "email": "john.doe@email.com",
        "phone": "(555) 123-4001",
        "summary": "Senior Python developer with 8 years of experience in backend systems, REST APIs, and cloud infrastructure. Passionate about clean code and automated testing.",
        "skills": ["Python", "Django", "Flask", "PostgreSQL", "AWS", "Docker", "CI/CD", "Redis", "Celery"],
        "experience": [
            ("Senior Backend Engineer", "TechCorp Inc.", "2020 – Present",
             "Led a team of 5 engineers building microservices in Python/Django. Reduced API latency by 40% through query optimization and caching with Redis."),
            ("Python Developer", "DataFlow Systems", "2017 – 2020",
             "Developed ETL pipelines processing 2M+ records daily. Built REST APIs with Flask and integrated third-party payment services."),
        ],
        "education": "B.S. Computer Science, MIT, 2016",
        "format": "pdf",
    },
    {
        "name": "Jane Smith",
        "email": "jane.smith@email.com",
        "phone": "(555) 123-4002",
        "summary": "Full-stack engineer specializing in React and Node.js with strong DevOps experience. Built and scaled applications serving 500K+ monthly active users.",
        "skills": ["JavaScript", "TypeScript", "React", "Node.js", "GraphQL", "MongoDB", "Kubernetes", "Terraform"],
        "experience": [
            ("Lead Full-Stack Developer", "WebScale Co.", "2019 – Present",
             "Architected a real-time dashboard using React and GraphQL, deployed on Kubernetes. Managed infrastructure-as-code with Terraform on GCP."),
            ("Frontend Developer", "PixelPerfect Agency", "2016 – 2019",
             "Built responsive web applications for 20+ clients using React and Vue.js. Implemented component libraries and design systems."),
        ],
        "education": "B.S. Software Engineering, Stanford University, 2016",
        "format": "pdf",
    },
    {
        "name": "Alex Johnson",
        "email": "alex.johnson@email.com",
        "phone": "(555) 123-4003",
        "summary": "Machine learning engineer with expertise in NLP and computer vision. Published 3 papers on transformer architectures. Experience deploying ML models at scale.",
        "skills": ["Python", "PyTorch", "TensorFlow", "scikit-learn", "NLP", "Computer Vision", "MLOps", "Hugging Face", "SQL"],
        "experience": [
            ("ML Engineer", "AI Solutions Ltd.", "2021 – Present",
             "Designed and deployed NLP models for document classification achieving 94% accuracy. Built ML pipelines using Kubeflow and MLflow."),
            ("Data Scientist", "Insight Analytics", "2018 – 2021",
             "Developed predictive models for customer churn reducing attrition by 25%. Created dashboards with Python and Plotly for executive reporting."),
        ],
        "education": "M.S. Artificial Intelligence, Carnegie Mellon University, 2018",
        "format": "txt",
    },
    {
        "name": "Maria Garcia",
        "email": "maria.garcia@email.com",
        "phone": "(555) 123-4004",
        "summary": "Cloud architect with 10 years of experience designing scalable distributed systems on AWS and Azure. Certified AWS Solutions Architect Professional.",
        "skills": ["AWS", "Azure", "Python", "Java", "Terraform", "CloudFormation", "Docker", "Kubernetes", "Microservices"],
        "experience": [
            ("Principal Cloud Architect", "CloudFirst Consulting", "2019 – Present",
             "Designed multi-region cloud architectures for Fortune 500 clients. Reduced infrastructure costs by 35% through right-sizing and reserved instances."),
            ("Senior DevOps Engineer", "NetOps Global", "2015 – 2019",
             "Automated deployment pipelines serving 100+ microservices. Implemented zero-downtime deployment strategies using blue-green and canary releases."),
        ],
        "education": "B.S. Information Technology, University of Texas at Austin, 2014",
        "format": "docx",
    },
    {
        "name": "David Lee",
        "email": "david.lee@email.com",
        "phone": "(555) 123-4005",
        "summary": "iOS and Android mobile developer with 6 years of experience. Expert in Swift, Kotlin, and React Native. Shipped 12 apps with combined 2M+ downloads.",
        "skills": ["Swift", "Kotlin", "React Native", "Flutter", "Firebase", "REST APIs", "Git", "Agile", "UI/UX Design"],
        "experience": [
            ("Senior Mobile Developer", "AppWorks Studio", "2020 – Present",
             "Led development of a fintech app in Swift/SwiftUI with 500K+ users. Integrated biometric auth, push notifications, and real-time chat."),
            ("Mobile Developer", "MobiTech Solutions", "2018 – 2020",
             "Built cross-platform apps using React Native for e-commerce clients. Optimized app performance reducing load times by 60%."),
        ],
        "education": "B.S. Computer Engineering, UCLA, 2017",
        "format": "pdf",
    },
    {
        "name": "Sarah Wilson",
        "email": "sarah.wilson@email.com",
        "phone": "(555) 123-4006",
        "summary": "Backend engineer with deep expertise in Java and Spring Boot. Experience building high-throughput payment processing systems handling $2B+ annually.",
        "skills": ["Java", "Spring Boot", "Python", "Kafka", "RabbitMQ", "MySQL", "Redis", "Microservices", "REST APIs"],
        "experience": [
            ("Staff Engineer", "FinServe Technologies", "2019 – Present",
             "Architected a payment processing platform using Java/Spring Boot and Kafka handling 10K transactions per second. Led PCI-DSS compliance efforts."),
            ("Backend Developer", "Enterprise Systems Inc.", "2016 – 2019",
             "Developed RESTful APIs for inventory management. Migrated monolith to microservices architecture reducing deployment time by 80%."),
        ],
        "education": "M.S. Computer Science, Georgia Tech, 2016",
        "format": "txt",
    },
    {
        "name": "Michael Brown",
        "email": "michael.brown@email.com",
        "phone": "(555) 123-4007",
        "summary": "Data engineer specializing in big data pipelines and analytics platforms. Expert in Spark, Airflow, and data warehouse design.",
        "skills": ["Python", "Apache Spark", "Airflow", "SQL", "dbt", "Snowflake", "BigQuery", "Kafka", "Data Modeling"],
        "experience": [
            ("Senior Data Engineer", "DataPipe Corp.", "2020 – Present",
             "Built real-time data pipelines with Spark Streaming and Kafka processing 50TB+ daily. Designed star schema data models in Snowflake."),
            ("Data Engineer", "Analytics Pro", "2017 – 2020",
             "Developed ETL workflows using Airflow and Python. Migrated legacy data warehouse to BigQuery reducing query costs by 60%."),
        ],
        "education": "B.S. Mathematics, University of Michigan, 2017",
        "format": "docx",
    },
    {
        "name": "Emily Chen",
        "email": "emily.chen@email.com",
        "phone": "(555) 123-4008",
        "summary": "Frontend engineer with expertise in modern JavaScript frameworks. Advocate for accessibility and performance. Speaker at React Conf 2024.",
        "skills": ["JavaScript", "TypeScript", "React", "Next.js", "CSS", "Tailwind CSS", "Web Accessibility", "Performance Optimization", "Testing"],
        "experience": [
            ("Senior Frontend Engineer", "UXFlow Inc.", "2021 – Present",
             "Led frontend architecture for a SaaS platform using Next.js and TypeScript. Achieved Lighthouse score of 98 and WCAG 2.1 AA compliance."),
            ("Frontend Developer", "Creative Digital", "2018 – 2021",
             "Built interactive data visualizations with D3.js and React. Implemented design systems used across 5 product teams."),
        ],
        "education": "B.A. Design & Computer Science, Rhode Island School of Design, 2018",
        "format": "pdf",
    },
    {
        "name": "Robert Taylor",
        "email": "robert.taylor@email.com",
        "phone": "(555) 123-4009",
        "summary": "Security engineer with expertise in application security, penetration testing, and compliance. OSCP and CISSP certified. Python scripting for security automation.",
        "skills": ["Python", "Security Auditing", "Penetration Testing", "OWASP", "Burp Suite", "Terraform", "AWS Security", "SOC 2", "Incident Response"],
        "experience": [
            ("Lead Security Engineer", "SecureStack Inc.", "2020 – Present",
             "Established application security program reducing critical vulnerabilities by 90%. Built automated security scanning pipeline with Python and SAST/DAST tools."),
            ("Security Analyst", "CyberGuard Services", "2017 – 2020",
             "Conducted penetration tests for 50+ clients across fintech and healthcare. Authored security policies and led incident response for critical breaches."),
        ],
        "education": "M.S. Cybersecurity, NYU Tandon School of Engineering, 2017",
        "format": "txt",
    },
    {
        "name": "Lisa Wang",
        "email": "lisa.wang@email.com",
        "phone": "(555) 123-4010",
        "summary": "Product-minded engineer with full-stack experience in Python and React. Skilled at translating business requirements into scalable technical solutions.",
        "skills": ["Python", "Django", "React", "PostgreSQL", "AWS", "Docker", "Agile", "Product Management", "Technical Writing"],
        "experience": [
            ("Engineering Manager", "ProductLab Inc.", "2021 – Present",
             "Managed a team of 8 engineers delivering a B2B SaaS platform. Drove adoption of Python/Django backend with React frontend serving 200+ enterprise clients."),
            ("Full-Stack Developer", "StartupXYZ", "2018 – 2021",
             "Built MVP from scratch using Django and React, growing to 50K users. Implemented Stripe billing, OAuth, and real-time notifications with WebSockets."),
        ],
        "education": "B.S. Computer Science, UC Berkeley, 2018",
        "format": "docx",
    },
]


def _format_resume_text(c: dict) -> str:
    """Format candidate data into a plain-text resume string."""
    lines = [
        c["name"].upper(),
        f'{c["email"]}  |  {c["phone"]}',
        "",
        "SUMMARY",
        c["summary"],
        "",
        "SKILLS",
        ", ".join(c["skills"]),
        "",
        "EXPERIENCE",
    ]
    for title, company, dates, desc in c["experience"]:
        lines.append(f"{title} — {company} ({dates})")
        lines.append(desc)
        lines.append("")
    lines.append("EDUCATION")
    lines.append(c["education"])
    return "\n".join(lines)


def _generate_pdf(c: dict, filepath: Path):
    """Generate a one-page PDF resume using reportlab."""
    cv = canvas.Canvas(str(filepath), pagesize=LETTER)
    width, height = LETTER
    y = height - inch

    cv.setFont("Helvetica-Bold", 18)
    cv.drawString(inch, y, c["name"])
    y -= 20
    cv.setFont("Helvetica", 10)
    cv.drawString(inch, y, f'{c["email"]}  |  {c["phone"]}')
    y -= 30

    cv.setFont("Helvetica-Bold", 12)
    cv.drawString(inch, y, "SUMMARY")
    y -= 16
    cv.setFont("Helvetica", 10)
    for line in _wrap_text(c["summary"], 90):
        cv.drawString(inch, y, line)
        y -= 14
    y -= 10

    cv.setFont("Helvetica-Bold", 12)
    cv.drawString(inch, y, "SKILLS")
    y -= 16
    cv.setFont("Helvetica", 10)
    for line in _wrap_text(", ".join(c["skills"]), 90):
        cv.drawString(inch, y, line)
        y -= 14
    y -= 10

    cv.setFont("Helvetica-Bold", 12)
    cv.drawString(inch, y, "EXPERIENCE")
    y -= 16
    for title, company, dates, desc in c["experience"]:
        cv.setFont("Helvetica-Bold", 10)
        cv.drawString(inch, y, f"{title} — {company} ({dates})")
        y -= 14
        cv.setFont("Helvetica", 10)
        for line in _wrap_text(desc, 90):
            cv.drawString(inch, y, line)
            y -= 14
        y -= 8

    y -= 4
    cv.setFont("Helvetica-Bold", 12)
    cv.drawString(inch, y, "EDUCATION")
    y -= 16
    cv.setFont("Helvetica", 10)
    cv.drawString(inch, y, c["education"])

    cv.save()


def _generate_docx(c: dict, filepath: Path):
    """Generate a DOCX resume using python-docx."""
    doc = Document()
    doc.add_heading(c["name"], level=0)
    doc.add_paragraph(f'{c["email"]}  |  {c["phone"]}')

    doc.add_heading("Summary", level=1)
    doc.add_paragraph(c["summary"])

    doc.add_heading("Skills", level=1)
    doc.add_paragraph(", ".join(c["skills"]))

    doc.add_heading("Experience", level=1)
    for title, company, dates, desc in c["experience"]:
        doc.add_heading(f"{title} — {company} ({dates})", level=2)
        doc.add_paragraph(desc)

    doc.add_heading("Education", level=1)
    doc.add_paragraph(c["education"])

    doc.save(str(filepath))


def _generate_txt(c: dict, filepath: Path):
    """Generate a plain-text resume."""
    filepath.write_text(_format_resume_text(c), encoding="utf-8")


def _wrap_text(text: str, max_chars: int) -> list[str]:
    """Simple word-wrap helper."""
    words = text.split()
    lines, current = [], ""
    for word in words:
        if current and len(current) + 1 + len(word) > max_chars:
            lines.append(current)
            current = word
        else:
            current = f"{current} {word}" if current else word
    if current:
        lines.append(current)
    return lines


GENERATORS = {
    "pdf": _generate_pdf,
    "docx": _generate_docx,
    "txt": _generate_txt,
}


def main():
    RESUMES_DIR.mkdir(parents=True, exist_ok=True)
    for c in CANDIDATES:
        fmt = c["format"]
        filename = f"resume_{c['name'].lower().replace(' ', '_')}.{fmt}"
        filepath = RESUMES_DIR / filename
        GENERATORS[fmt](c, filepath)
        print(f"  Created {filepath}")
    print(f"\nGenerated {len(CANDIDATES)} resumes in {RESUMES_DIR}/")


if __name__ == "__main__":
    main()
