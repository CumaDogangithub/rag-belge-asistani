from belge_asistani.cli import main


def test_ask_with_pdf(tmp_path, settings, contract_pdf, capsys):
    path = tmp_path / "kira.pdf"
    path.write_bytes(contract_pdf)
    code = main(["ask", "Aylık", "kira", "bedeli", "ne", "kadar?", "--pdf", str(path)], settings=settings)
    assert code == 0
    out = capsys.readouterr().out
    assert "kira.pdf: eklendi" in out
    assert "25.000 TL" in out
    assert "Kaynaklar:" in out and "*[" in out


def test_ingest_directory_reports_failures(tmp_path, settings, contract_pdf, capsys):
    (tmp_path / "iyi.pdf").write_bytes(contract_pdf)
    (tmp_path / "bozuk.pdf").write_bytes(b"pdf degil")
    (tmp_path / "not.txt").write_text("atlanır")
    code = main(["ingest", str(tmp_path)], settings=settings)
    captured = capsys.readouterr()
    assert code == 1
    assert "iyi.pdf: eklendi" in captured.out
    assert "bozuk.pdf" in captured.err and "bellek içi" in captured.err
    assert "not.txt" not in captured.out + captured.err


def test_list_empty(settings, capsys):
    assert main(["list"], settings=settings) == 0
    assert "Henüz belge yok" in capsys.readouterr().out


def test_delete_missing(settings, capsys):
    assert main(["delete", "5"], settings=settings) == 1


def test_bad_settings(capsys):
    from belge_asistani.config import Settings

    assert main(["list"], settings=Settings(llm_provider="nope")) == 2
    assert "LLM_PROVIDER" in capsys.readouterr().err
