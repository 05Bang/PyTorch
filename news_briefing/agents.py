from crewai import Agent, LLM
# crewai.Agent : 에이전트의 역할/목표/배경/도구를 정의하는 핵심 클래스.
#                내부적으로 role, goal, backstory가 시스템 프롬프트로 조합된다.
# crewai.LLM   : LiteLLM을 래핑한 CrewAI 전용 LLM 클래스.
#                model 문자열의 "anthropic/" 접두사가 LiteLLM에게 Anthropic SDK를 사용하라고 알린다.

from crewai_tools import SerperDevTool
# SerperDevTool: serper.dev API를 호출해 구글 검색 결과를 구조화된 JSON으로 반환하는 도구.
#                환경변수 SERPER_API_KEY를 자동으로 읽으며, 생성자에 별도 인자가 필요 없다.
#                DuckDuckGo 대신 사용하는 이유: 속도가 빠르고 결과가 title/snippet/url로 구조화됨.


def create_llm() -> LLM:
    """
    LLM 인스턴스를 생성해 반환한다.

    별도 함수로 분리한 이유:
    - 3개 에이전트가 동일한 LLM 설정을 공유하되, 인스턴스는 한 번만 생성하기 위해.
    - 모델/온도 변경이 필요할 때 이 함수 하나만 수정하면 된다.

    model="anthropic/claude-sonnet-4-6":
    - "anthropic/" 접두사가 없으면 LiteLLM이 OpenAI로 라우팅 → API 키 오류 발생.
    - 반드시 이 형식을 사용해야 한다.

    temperature=0.3:
    - 뉴스 요약은 사실 기반이어야 하므로 창의성보다 정확성을 우선.
    - 값이 높을수록(1.0에 가까울수록) 창의적이지만 환각(hallucination) 위험 증가.
    """
    return LLM(
        model="anthropic/claude-sonnet-4-6",
        temperature=0.3,
    )


def create_agents(llm: LLM) -> tuple:
    """
    3개의 에이전트(Researcher, Analyst, Editor)를 생성해 튜플로 반환한다.

    tuple로 반환하는 이유:
    - 호출부(crew.py)에서 researcher, analyst, editor = create_agents(llm) 형태로
      언패킹해 바로 사용할 수 있어 가독성이 좋다.

    에이전트 역할 분담:
    - Researcher : SerperDevTool로 실제 웹 검색 수행 → 뉴스 원문 수집
    - Analyst    : Researcher 출력을 받아 핵심 인사이트 추출 (도구 불필요)
    - Editor     : Analyst 출력을 받아 한국어 브리핑 보고서 작성 (도구 불필요)
    """
    # Researcher만 검색 도구가 필요하다.
    # Analyst와 Editor는 이전 Task의 출력을 context로 전달받으므로 도구가 불필요하다.
    search_tool = SerperDevTool()

    researcher = Agent(
        role="뉴스 리서처",
        # role: 에이전트의 정체성. "당신은 뉴스 리서처입니다"처럼 시스템 프롬프트에 삽입된다.

        goal="주어진 토픽에 대한 최신 뉴스 기사를 검색하고 원문 내용을 정확하게 수집한다.",
        # goal: 에이전트가 달성해야 할 목표. Task description과 합쳐져 LLM 지시문을 구성한다.

        backstory=(
            "당신은 인터넷에서 최신 뉴스를 빠르고 정확하게 찾아내는 전문 리서처입니다. "
            "신뢰할 수 있는 뉴스 소스를 식별하고 핵심 내용을 빠짐없이 수집합니다."
        ),
        # backstory: 에이전트의 배경 스토리. LLM이 역할에 더 일관되게 응답하도록 돕는다.
        # 너무 길면 오히려 방해가 되므로 역할에 맞는 짧고 명확한 설명을 사용한다.

        tools=[search_tool],
        # tools: 이 에이전트가 사용할 수 있는 도구 목록.
        # Researcher만 SerperDevTool을 받고, 나머지는 빈 리스트.

        llm=llm,
        # llm: 이 에이전트가 추론에 사용할 LLM 인스턴스.

        verbose=True,
        # verbose=True: 에이전트의 사고 과정(Thought/Action/Observation)을 콘솔에 출력.
        # 학습 및 디버깅 목적에 필수적이다. 프로덕션 환경에서는 False로 변경한다.

        allow_delegation=False,
        # allow_delegation=False: 에이전트가 다른 에이전트에게 작업을 위임하는 것을 금지.
        # Sequential process에서 위임을 허용하면 예상치 못한 실행 루프가 생길 수 있다.
    )

    analyst = Agent(
        role="뉴스 분석가",
        goal="수집된 뉴스 기사들을 분석하여 핵심 인사이트와 주요 트렌드를 추출한다.",
        backstory=(
            "당신은 복잡한 뉴스 정보를 분석하여 핵심을 파악하는 전문 분석가입니다. "
            "여러 뉴스 소스를 종합하여 가장 중요한 인사이트를 논리적으로 도출합니다."
        ),
        tools=[],
        # 도구 없음: Researcher의 Task 출력을 context로 전달받아 텍스트만 처리한다.
        llm=llm,
        verbose=True,
        allow_delegation=False,
    )

    editor = Agent(
        role="뉴스 에디터",
        goal="분석된 인사이트를 바탕으로 한국어로 깔끔하고 읽기 쉬운 뉴스 브리핑 보고서를 작성한다.",
        backstory=(
            "당신은 독자들이 쉽게 이해할 수 있도록 뉴스를 정리하는 전문 편집자입니다. "
            "복잡한 정보를 명확하고 간결한 한국어로 구조화하는 능력이 뛰어납니다."
        ),
        tools=[],
        llm=llm,
        verbose=True,
        allow_delegation=False,
    )

    return researcher, analyst, editor
