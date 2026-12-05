import io
import os
from datetime import datetime, timezone
import chess.pgn
import requests
from chessdotcom import Client, get_player_game_archives, get_player_games_by_month
from mcp.server.mcpserver import MCPServer
from mcp.server.transport_security import TransportSecuritySettings

STOCKFISH_API_URL = "https://stockfish.online/api/s/v2.php"
Client.request_config["headers"]["User-Agent"] = "Chess-Analysis-MCP/1.0"

mcp = MCPServer("checkomato")


def _query_stockfish(fen: str, depth: int = 10) -> dict:
    """Query Stockfish Online API for a given FEN and depth."""
    try:
        response = requests.get(
            STOCKFISH_API_URL,
            params={"fen": fen, "depth": depth},
            timeout=30,
        )
        response.raise_for_status()
        return response.json()
    except (requests.RequestException, ValueError) as exc:
        return {"success": False, "error": str(exc)}


def _eval_to_cp(analysis: dict, perspective_white: bool) -> float | None:
    """Convert Stockfish evaluation/mate into centipawns from the player's perspective."""
    mate = analysis.get("mate")
    if mate is not None:
        cp = 10000.0 if mate > 0 else -10000.0
        return cp if perspective_white else -cp

    evaluation = analysis.get("evaluation")
    if evaluation is None:
        return None
    cp = float(evaluation) * 100.0
    return cp if perspective_white else -cp


def _classify_mistake(cp_loss: float) -> str | None:
    """Classify centipawn loss into inaccuracy, mistake, or blunder."""
    if cp_loss >= 200:
        return "blunder"
    if cp_loss >= 100:
        return "mistake"
    if cp_loss >= 50:
        return "inaccuracy"
    return None


def _game_phase(move_number: int) -> str:
    """Estimate game phase from full-move number."""
    if move_number <= 12:
        return "opening"
    if move_number <= 30:
        return "middlegame"
    return "endgame"


@mcp.tool()
def get_latest_games(username: str, limit: int = 5) -> list[dict]:
    """Fetch the latest Chess.com games for a player, including PGN and final FEN."""
    archives_resp = get_player_game_archives(username)
    archives = archives_resp.json.get("archives", [])

    games = []
    for archive_url in reversed(archives):
        parts = archive_url.rstrip("/").split("/")
        year, month = parts[-2], parts[-1]
        month_resp = get_player_games_by_month(username, year=year, month=month)
        month_games = month_resp.json.get("games", [])

        for g in reversed(month_games):
            end_time = datetime.fromtimestamp(g["end_time"], tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
            games.append({
                "end_time": end_time,
                "url": g.get("url", ""),
                "time_class": g.get("time_class", ""),
                "time_control": g.get("time_control", ""),
                "white": g["white"],
                "black": g["black"],
                "fen": g.get("fen", ""),
                "pgn": g.get("pgn", ""),
            })
            if len(games) >= limit:
                return games
    return games


@mcp.tool()
def analyze_position(fen: str, depth: int = 12) -> dict:
    """Analyze a single chess position (FEN) using the Stockfish Online API."""
    return _query_stockfish(fen, depth=depth)


@mcp.tool()
def analyze_game_in_depth(
    pgn: str,
    player_username: str,
    depth: int = 10,
    max_moves: int = 40,
) -> dict:
    """Analyze a player's moves in a PGN using Stockfish to find inaccuracies, mistakes, and blunders."""
    game = chess.pgn.read_game(io.StringIO(pgn))
    if game is None:
        return {"error": "Could not parse PGN"}

    white_name = game.headers.get("White", "").lower()
    black_name = game.headers.get("Black", "").lower()
    target = player_username.lower()

    if target == white_name:
        player_color = chess.WHITE
    elif target == black_name:
        player_color = chess.BLACK
    else:
        return {"error": f"Player '{player_username}' not found in PGN headers ({white_name} vs {black_name})"}

    board = game.board()
    mistakes = []
    analyzed_moves = 0

    for move in game.mainline_moves():
        if analyzed_moves >= max_moves:
            break

        is_player_turn = board.turn == player_color
        move_number = board.fullmove_number

        if is_player_turn:
            fen_before = board.fen()
            san_move = board.san(move)
            board.push(move)
            fen_after = board.fen()

            eval_before = _query_stockfish(fen_before, depth=depth)
            eval_after = _query_stockfish(fen_after, depth=depth)

            cp_before = _eval_to_cp(eval_before, player_color == chess.WHITE)
            cp_after = _eval_to_cp(eval_after, player_color == chess.WHITE)

            if cp_before is not None and cp_after is not None:
                cp_loss = max(0.0, cp_before - cp_after)
                severity = _classify_mistake(cp_loss)
                if severity:
                    mistakes.append({
                        "move_number": move_number,
                        "phase": _game_phase(move_number),
                        "played_move": san_move,
                        "best_move": eval_before.get("bestmove", ""),
                        "severity": severity,
                        "cp_loss": round(cp_loss, 1),
                        "eval_before": eval_before.get("evaluation"),
                        "eval_after": eval_after.get("evaluation"),
                    })
            analyzed_moves += 1
        else:
            board.push(move)

    return {
        "player": player_username,
        "color": "white" if player_color == chess.WHITE else "black",
        "analyzed_moves": analyzed_moves,
        "mistakes_count": len(mistakes),
        "mistakes": mistakes,
    }


@mcp.tool()
def analyze_player_habits(username: str, limit: int = 5, depth: int = 10) -> dict:
    """Analyze a player's latest games to summarize recurring mistakes and habits by game phase."""
    games = get_latest_games(username, limit=limit)
    phase_counts = {"opening": 0, "middlegame": 0, "endgame": 0}
    severity_counts = {"inaccuracy": 0, "mistake": 0, "blunder": 0}
    all_mistakes = []
    game_summaries = []

    for g in games:
        pgn = g.get("pgn", "")
        if not pgn:
            continue
        report = analyze_game_in_depth(pgn, player_username=username, depth=depth, max_moves=35)
        if "error" in report:
            continue

        for m in report["mistakes"]:
            phase_counts[m["phase"]] += 1
            severity_counts[m["severity"]] += 1
            all_mistakes.append({"game_url": g["url"], **m})

        game_summaries.append({
            "url": g["url"],
            "end_time": g["end_time"],
            "time_class": g["time_class"],
            "color": report["color"],
            "mistakes_count": report["mistakes_count"],
        })

    worst_mistakes = sorted(all_mistakes, key=lambda x: x["cp_loss"], reverse=True)[:10]

    return {
        "username": username,
        "games_analyzed": len(game_summaries),
        "severity_counts": severity_counts,
        "phase_counts": phase_counts,
        "worst_mistakes": worst_mistakes,
        "games": game_summaries,
    }


if __name__ == "__main__":
    transport = os.environ.get("MCP_TRANSPORT", "streamable-http")
    if transport == "stdio":
        mcp.run(transport="stdio")
    else:
        import uvicorn

        host = os.environ.get("HOST", "0.0.0.0")
        port = int(os.environ.get("PORT", "8000"))
        app = mcp.streamable_http_app(
            transport_security=TransportSecuritySettings(
                enable_dns_rebinding_protection=True,
                allowed_hosts=["checkomato.onrender.com", "localhost:*", "127.0.0.1:*"],
            ),
        )
        uvicorn.run(app, host=host, port=port)
