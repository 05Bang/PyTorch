from crewai import Agent, Task
# crewai.Task : 에이전트에게 할당되는 구체적인 작업 단위.
#               description(무엇을 할지), expected_output(어떤 형태로 돌려줄지),
#               agent(누가 할지), context(이전 Task 출력을 이어받을지)를 지정한다.


def create_tasks(
    researcher: Agent,
    analyst: Agent,
    editor: Agent,
    topic: str,
    date_str: str,
) -> list:
    """
    3개의 Task를 생성해 리스트로 반환한다.

    topic과 date_str을 인자로 받는 이유:
    - Task의 description에 동적으로 삽입하기 위해.
    - 에이전트 정의(agents.py)는 재사용 가능하게 고정하고, Task만 실행마다 달라진다.

    list로 반환하는 이유:
    - crew.py에서 Crew(tasks=[...])에 순서대로 넘겨야 하고,
      마지막 Task(tasks[-1])에 output_file을 동적으로 설정하기 위해 인덱스 접근이 필요하다.

    Task 체이닝 구조:
    research_task → (context) → analysis_task → (context) → editing_task
    """

    research_task = Task(
        description=(
            f"'{topic}'에 관한 {date_str} 기준 최신 뉴스를 웹에서 검색하라. "
            "최소 5개의 관련 뉴스 기사를 찾아 각 기사의 제목, 출처(URL), "
            "핵심 내용(2~3문장)을 포함한 요약을 수집하라. "
            "결과는 번호가 매겨진 구조화된 목록 형태로 반환하라."
        ),
        # description: LLM에게 전달되는 실제 지시문.
        # 구체적일수록 좋다: "몇 개", "어떤 정보", "어떤 형식"을 명확히 명시한다.

        expected_output=(
            "번호가 매겨진 뉴스 기사 목록. "
            "각 항목은 제목, 출처/URL, 날짜, 핵심 내용 요약(2~3문장)을 포함해야 한다."
        ),
        # expected_output: LLM이 Task 완료 여부를 판단하는 기준.
        # 다음 Task의 context로 전달될 때 이 형식의 텍스트가 넘어간다.

        agent=researcher,
        # 이 Task를 수행할 에이전트. Researcher가 SerperDevTool로 실제 검색을 수행한다.
    )

    analysis_task = Task(
        description=(
            f"리서처가 수집한 '{topic}' 관련 뉴스 기사들을 분석하라. "
            "다음 4가지를 식별해서 보고하라:\n"
            "1. 가장 중요한 3~5가지 핵심 인사이트\n"
            "2. 뉴스들 사이의 공통 트렌드나 패턴\n"
            "3. 주목할만한 수치나 데이터 포인트\n"
            "4. 향후 전망이나 시사점"
        ),
        expected_output=(
            "구조화된 분석 보고서. "
            "핵심 인사이트(불릿 포인트), 주요 트렌드, 주목 데이터/수치, "
            "시사점 및 전망 섹션을 포함해야 한다."
        ),
        agent=analyst,
        context=[research_task],
        # context=[research_task]: research_task의 출력이 이 Task의 입력 컨텍스트로 자동 추가된다.
        # CrewAI는 이전 Task의 출력 텍스트를 "관련 컨텍스트"로 시스템 프롬프트에 붙여넣는다.
        # 덕분에 Analyst는 별도 도구 없이 Researcher의 검색 결과 전체를 읽을 수 있다.
    )

    editing_task = Task(
        description=(
            f"분석가의 인사이트를 바탕으로 '{topic}'에 대한 {date_str} 뉴스 브리핑을 "
            "한국어 마크다운 형식으로 작성하라. 반드시 다음 구조를 따라야 한다:\n"
            "1. # 제목 및 날짜\n"
            "2. ## 핵심 요약 (3~4문장)\n"
            "3. ## 주요 뉴스 (번호 목록, 각 1~2문장)\n"
            "4. ## 심층 인사이트\n"
            "5. ## 주요 수치 및 데이터\n"
            "6. ## 전망 및 시사점\n"
            "전체 보고서는 한국어로 작성하되, 고유명사와 브랜드명은 원문 병기 가능."
        ),
        expected_output=(
            "완성된 한국어 마크다운 뉴스 브리핑 보고서. "
            "# 제목으로 시작하며 모든 6개 섹션이 채워진 600~1000 단어 분량이어야 한다."
        ),
        agent=editor,
        context=[analysis_task],
        # context=[analysis_task]: analysis_task의 출력을 컨텍스트로 받아 최종 보고서를 작성.
        # output_file은 crew.py에서 동적으로 설정한다 (topic과 날짜를 파일명에 포함하기 위해).
    )

    return [research_task, analysis_task, editing_task]
