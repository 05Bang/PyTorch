from datetime import datetime
from pathlib import Path
# pathlib.Path: os.path 대신 사용한다.
#               경로 연산이 직관적이고 (/) 연산자로 경로를 결합할 수 있으며 크로스플랫폼 호환이 된다.

from crewai import Crew, Process
# crewai.Crew   : 에이전트 + 태스크를 묶어 실행하는 최상위 오케스트레이터.
#                 agents, tasks, process를 받아 멀티 에이전트 워크플로우를 실행한다.
# crewai.Process: 태스크 실행 순서 전략을 나타내는 열거형.
#   Process.sequential   → 태스크를 순서대로 하나씩 실행. 이전 태스크가 끝나야 다음이 시작된다.
#   Process.hierarchical → 매니저 LLM이 에이전트에게 작업을 동적으로 분배 (복잡도 높음).
#   이 프로젝트는 3개 태스크가 명확한 순서 의존성이 있으므로 sequential을 사용한다.

from agents import create_llm, create_agents
from tasks import create_tasks


def run_news_briefing(topic: str) -> str:
    """
    뉴스 브리핑 워크플로우 전체를 실행하고 저장된 파일 경로를 반환한다.

    단일 함수로 묶는 이유:
    - main.py가 Crew, Process 등의 내부 구현을 몰라도 된다 (캡슐화).
    - CLI 대신 웹 API나 스케줄러로 교체할 때 이 함수 시그니처만 유지하면 된다.

    str을 반환하는 이유:
    - main.py가 생성된 파일 경로를 사용자에게 출력할 수 있도록 전달하기 위해.
    """
    date_str = datetime.now().strftime("%Y년 %m월 %d일")
    # 한국어 형식 날짜: Task description 안에 삽입되어 LLM에게 "오늘 날짜"를 알려준다.
    # LLM은 학습 데이터의 날짜를 기준으로 판단할 수 있으므로 명시적으로 전달하는 것이 중요하다.

    date_file = datetime.now().strftime("%Y%m%d")
    # 파일명에 사용할 날짜: 공백이나 특수문자 없는 숫자 형식 (OS 파일명 호환).

    llm = create_llm()
    researcher, analyst, editor = create_agents(llm)
    # create_agents가 tuple을 반환하므로 언패킹으로 바로 세 변수에 할당한다.

    tasks = create_tasks(researcher, analyst, editor, topic, date_str)

    # 출력 디렉토리 생성
    output_dir = Path(__file__).parent / "output"
    # Path(__file__).parent: 이 스크립트(crew.py)가 위치한 디렉토리 기준으로 output/ 생성.
    # 절대 경로를 사용하는 이유: 어느 디렉토리에서 실행해도 항상 news_briefing/output/에 저장된다.

    output_dir.mkdir(exist_ok=True)
    # exist_ok=True: 디렉토리가 이미 있어도 오류 없이 넘어간다.
    # 처음 실행 시 output/가 없으면 자동으로 생성된다.

    safe_topic = topic.replace(" ", "_").replace("/", "-")
    # 파일명에 공백이나 슬래시가 포함되면 OS에서 문제가 발생하므로 안전한 문자로 치환.

    output_path = output_dir / f"briefing_{safe_topic}_{date_file}.md"

    tasks[-1].output_file = str(output_path)
    # tasks[-1]: 마지막 Task인 editing_task에 output_file을 설정한다.
    # tasks.py에서 output_file을 설정하지 않고 여기서 동적으로 설정하는 이유:
    # - topic과 날짜 정보가 crew.py 실행 시점에 결정되기 때문.
    # - tasks.py는 파일 경로를 알 필요가 없어 역할이 명확히 분리된다.
    # 반드시 crew.kickoff() 호출 전에 설정해야 한다.

    crew = Crew(
        agents=[researcher, analyst, editor],
        tasks=tasks,
        # agents와 tasks의 순서가 일치하면 verbose 로그를 읽기 쉽다.
        # Process.sequential일 때 tasks 리스트의 순서대로 실행된다.

        process=Process.sequential,
        # 왜 sequential인가?
        # - research → analysis → editing 순서로 데이터 의존성이 있어 병렬 실행이 불가능하다.
        # - hierarchical은 매니저 LLM 호출이 추가되어 API 비용과 복잡성이 증가한다.
        # - 토이 프로젝트에서는 sequential이 가장 명확하고 디버깅하기 쉽다.

        verbose=True,
        # Crew 수준의 verbose: 각 Task 시작/완료 시 구분선과 로그를 출력한다.
    )

    crew.kickoff()
    # kickoff(): Crew 실행의 진입점.
    # tasks 리스트를 Process 전략에 따라 순서대로 실행한다.
    # output_file이 설정된 Task는 완료 후 자동으로 파일에 저장된다.

    print(f"\n보고서 저장 완료: {output_path}")
    return str(output_path)
