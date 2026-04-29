import argparse
# argparse: 파이썬 표준 라이브러리의 CLI 인자 파서.
#           --topic "AI 반도체" 형태의 인자를 처리하기 위해 사용한다.
#           click이나 typer 같은 외부 패키지 없이 표준 라이브러리만으로 충분하다.

from pathlib import Path
from dotenv import load_dotenv
# python-dotenv의 load_dotenv: .env 파일을 읽어 os.environ에 키/값 쌍을 등록한다.
# 반드시 crewai 관련 모듈 import 전에 호출해야 한다.
# 이유: crewai.LLM 인스턴스 생성 시점에 ANTHROPIC_API_KEY가 환경변수에 있어야 하기 때문.
# import 순서 자체보다 중요한 것은 "LLM 객체 생성 전에 load_dotenv가 실행되어야 한다"는 것이다.

load_dotenv(Path(__file__).parent / ".env")
# Path(__file__).parent / ".env": 이 스크립트(main.py)와 같은 디렉토리의 .env 파일을 가리킨다.
# 절대 경로를 명시하는 이유: python main.py를 news_briefing/ 밖에서 실행해도 정확히 찾는다.
# ex) python /home/user/PyTorch/news_briefing/main.py --topic "AI" 도 동작.

from crew import run_news_briefing
# load_dotenv() 이후에 import하면 crew.py → agents.py → crewai가 로드되는 시점에
# 환경변수가 이미 설정된 상태가 보장된다.


def main():
    parser = argparse.ArgumentParser(
        description=(
            "CrewAI 뉴스 브리핑 봇 — "
            "AI 에이전트 3명이 협력해서 최신 뉴스를 검색·분석하고 한국어 보고서를 생성합니다."
        )
    )
    parser.add_argument(
        "--topic",
        type=str,
        required=True,
        # required=True: --topic 없이 실행하면 argparse가 자동으로 사용법을 출력하고 종료한다.
        # 사용자가 토픽 없이 실행하는 실수를 방지한다.
        help='검색할 뉴스 토픽 (예: "AI 반도체", "한국 경제", "climate change")',
    )
    args = parser.parse_args()

    print(f"토픽 '{args.topic}'에 대한 뉴스 브리핑을 시작합니다...\n")
    print("=" * 60)

    output_path = run_news_briefing(topic=args.topic)

    print("=" * 60)
    print(f"\n완료! 결과 파일: {output_path}")


if __name__ == "__main__":
    main()
    # __name__ == "__main__" 가드:
    # python main.py 로 직접 실행할 때만 main()이 호출된다.
    # import main 형태로 불러올 때는 실행되지 않는다 (단위 테스트 작성 시 중요).
